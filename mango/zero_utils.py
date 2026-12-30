"""
ZeRO-3 and FSDP Integration for MANGO Optimizer

Provides distributed training capabilities with intelligent parameter sharding
based on MANGO compression policies. Integrates with PyTorch FSDP and
DeepSpeed ZeRO for large-scale model training.
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
import logging
from collections import defaultdict
import functools

try:
    import deepspeed
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    HAS_DEEPSPEED = True
except ImportError:
    HAS_DEEPSPEED = False
    print("Warning: DeepSpeed not available, ZeRO-3 features disabled")


class MANGOShardingPolicy:
    """
    Intelligent sharding policy based on MANGO compression decisions.
    
    Determines which parameters should be sharded based on:
    - Compression ratios predicted by the policy network
    - Parameter size and communication costs
    - Memory constraints and bandwidth limitations
    """
    
    def __init__(
        self,
        compression_config: Dict[str, Any],
        min_shard_size: int = 1e6,  # Minimum parameters to shard
        communication_budget: float = 0.1,  # Fraction of time for communication
        memory_efficiency_threshold: float = 0.3  # Minimum memory savings to shard
    ):
        """
        Initialize sharding policy.
        
        Args:
            compression_config: MANGO compression configuration
            min_shard_size: Minimum parameter count to consider sharding
            communication_budget: Maximum communication overhead fraction
            memory_efficiency_threshold: Minimum memory efficiency to enable sharding
        """
        self.compression_config = compression_config
        self.min_shard_size = min_shard_size
        self.communication_budget = communication_budget
        self.memory_efficiency_threshold = memory_efficiency_threshold
        
        self.logger = logging.getLogger(__name__)
        
        # Sharding statistics
        self.sharding_stats = {
            'total_parameters': 0,
            'sharded_parameters': 0,
            'compression_enabled_parameters': 0,
            'communication_savings': 0.0
        }
    
    def should_shard_module(
        self, 
        module: nn.Module, 
        module_name: str = ""
    ) -> bool:
        """
        Determine if a module should be sharded.
        
        Args:
            module: PyTorch module to evaluate
            module_name: Name/path of the module
            
        Returns:
            True if module should be sharded
        """
        # Count parameters in module
        param_count = sum(p.numel() for p in module.parameters())
        
        # Don't shard small modules
        if param_count < self.min_shard_size:
            return False
        
        # Estimate compression ratio for this module type
        compression_ratio = self._estimate_compression_ratio(module, module_name)
        
        # Calculate memory efficiency
        memory_efficiency = 1.0 - (1.0 / compression_ratio)
        
        # Shard if compression provides sufficient memory savings
        should_shard = memory_efficiency > self.memory_efficiency_threshold
        
        # Update statistics
        self.sharding_stats['total_parameters'] += param_count
        if should_shard:
            self.sharding_stats['sharded_parameters'] += param_count
            if compression_ratio > 1.1:  # Significant compression
                self.sharding_stats['compression_enabled_parameters'] += param_count
        
        self.logger.debug(f"Module {module_name}: {param_count:,} params, "
                         f"compression={compression_ratio:.2f}x, shard={should_shard}")
        
        return should_shard
    
    def _estimate_compression_ratio(
        self, 
        module: nn.Module, 
        module_name: str
    ) -> float:
        """
        Estimate compression ratio for a specific module.
        
        Args:
            module: PyTorch module
            module_name: Module name/path
            
        Returns:
            Estimated compression ratio
        """
        # Base compression from MANGO configuration
        base_ratio = 1.0
        
        if 'rank' in self.compression_config:
            # Low-rank compression ratio estimation
            rank = self.compression_config['rank']
            
            # Estimate based on module type and typical shapes
            if isinstance(module, nn.Linear):
                # For linear layers, compression depends on input/output dims
                in_features = getattr(module, 'in_features', 512)
                out_features = getattr(module, 'out_features', 512)
                
                # Compression ratio for low-rank approximation
                original_params = in_features * out_features
                compressed_params = rank * (in_features + out_features)
                base_ratio = original_params / max(compressed_params, 1)
                
            elif isinstance(module, nn.Conv2d):
                # For conv layers, compression is more limited
                base_ratio = 1.5  # Conservative estimate
                
            elif 'attention' in module_name.lower() or 'transformer' in module_name.lower():
                # Attention modules compress well with low-rank
                base_ratio = 3.0  # Aggressive compression for attention
        
        # Additional compression from quantization
        if 'bits_p' in self.compression_config:
            bits_p = self.compression_config['bits_p']
            quant_ratio = 32.0 / max(bits_p, 4)  # Quantization compression
            base_ratio *= quant_ratio
        
        return max(1.0, base_ratio)
    
    def get_sharding_statistics(self) -> Dict[str, Any]:
        """Get comprehensive sharding statistics."""
        total_params = self.sharding_stats['total_parameters']
        sharded_params = self.sharding_stats['sharded_parameters']
        
        return {
            'total_parameters': total_params,
            'sharded_parameters': sharded_params,
            'sharding_ratio': sharded_params / max(total_params, 1),
            'compression_enabled_parameters': self.sharding_stats['compression_enabled_parameters'],
            'estimated_memory_savings': (sharded_params / max(total_params, 1)) * 0.7,  # Estimate
            'communication_overhead': self.sharding_stats.get('communication_overhead', 0.0)
        }


class MANGOFSDPWrapper:
    """
    FSDP wrapper with MANGO-aware sharding and compression.
    
    Integrates MANGO optimizer with PyTorch Fully Sharded Data Parallel
    for efficient distributed training.
    """
    
    def __init__(
        self,
        model: nn.Module,
        mango_optimizer,
        auto_wrap_policy: Optional[Callable] = None,
        sharding_strategy: str = "full_shard",
        backward_prefetch: str = "backward_pre",
        mixed_precision: bool = True
    ):
        """
        Initialize MANGO FSDP wrapper.
        
        Args:
            model: PyTorch model to wrap
            mango_optimizer: MANGO optimizer instance
            auto_wrap_policy: FSDP auto-wrapping policy
            sharding_strategy: FSDP sharding strategy
            backward_prefetch: Backward prefetch strategy
            mixed_precision: Enable mixed precision training
        """
        self.base_model = model
        self.mango_optimizer = mango_optimizer
        self.mixed_precision = mixed_precision
        
        # Create MANGO-aware sharding policy
        compression_config = getattr(mango_optimizer, 'compression_config', {})
        if hasattr(compression_config, '__dict__'):
            compression_config = compression_config.__dict__
        
        self.sharding_policy = MANGOShardingPolicy(compression_config)
        
        # Setup FSDP configuration
        if auto_wrap_policy is None:
            auto_wrap_policy = functools.partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls={nn.TransformerEncoderLayer, nn.TransformerDecoderLayer}
            )
        
        # Mixed precision setup
        if mixed_precision:
            from torch.distributed.fsdp.mixed_precision import MixedPrecision
            mp_policy = MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16
            )
        else:
            mp_policy = None
        
        # Wrap model with FSDP
        self.model = FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mp_policy,
            backward_prefetch=backward_prefetch,
            device_id=torch.cuda.current_device() if torch.cuda.is_available() else None
        )
        
        # Setup gradient scaler for mixed precision
        if mixed_precision:
            self.grad_scaler = ShardedGradScaler()
        else:
            self.grad_scaler = None
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("MANGO FSDP wrapper initialized")
    
    def setup_compression_hooks(self):
        """
        Setup compression hooks that work with FSDP parameter lifecycle.
        
        FSDP manages parameter sharding, so we need to hook into the
        appropriate points for compression.
        """
        def compression_hook(module, grad_input, grad_output):
            """Hook to apply MANGO compression after gradient computation."""
            if hasattr(module, '_fsdp_wrapped_module'):
                # Apply compression to FSDP-wrapped parameters
                wrapped_module = module._fsdp_wrapped_module
                
                for param in wrapped_module.parameters():
                    if param.grad is not None:
                        param_id = id(param)
                        
                        # Get compression config from MANGO optimizer
                        compression_config = self.mango_optimizer.get_compression_config()
                        
                        # Apply compression
                        compressed_grad, metadata = self.mango_optimizer._compress_gradient(
                            param, param_id, compression_config
                        )
                        
                        # Replace gradient with compressed version
                        param.grad.data = compressed_grad
        
        # Register hooks on FSDP modules
        for module in self.model.modules():
            if hasattr(module, '_fsdp_wrapped_module'):
                module.register_backward_hook(compression_hook)
    
    def train_step(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Perform one training step with FSDP + MANGO compression.
        
        Args:
            inputs: Input batch
            targets: Target batch
            criterion: Loss function
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        # Forward pass
        if self.grad_scaler:
            with torch.cuda.amp.autocast():
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
            
            # Scaled backward pass
            self.grad_scaler.scale(loss).backward()
            
            # Optimizer step with gradient scaling
            self.grad_scaler.step(self.mango_optimizer)
            self.grad_scaler.update()
        else:
            outputs = self.model(inputs)
            loss = criterion(outputs, targets)
            
            loss.backward()
            self.mango_optimizer.step()
        
        self.mango_optimizer.zero_grad()
        
        # Collect metrics
        metrics = {
            'loss': loss.item(),
            'batch_size': inputs.size(0)
        }
        
        # Add MANGO compression stats
        if hasattr(self.mango_optimizer, 'get_compression_stats'):
            compression_stats = self.mango_optimizer.get_compression_stats()
            if isinstance(compression_stats, dict) and 'error' not in compression_stats:
                metrics.update({
                    'compression_ratio': compression_stats.get('avg_compression_ratio', 1.0),
                    'compression_error': compression_stats.get('avg_compression_error', 0.0)
                })
        
        return metrics
    
    def get_model_state_dict(self) -> Dict[str, torch.Tensor]:
        """Get consolidated model state dict from FSDP shards."""
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT):
            return self.model.state_dict()
    
    def load_model_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        """Load model state dict into FSDP shards."""
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT):
            self.model.load_state_dict(state_dict)
    
    def get_memory_stats(self) -> Dict[str, float]:
        """Get memory usage statistics."""
        stats = {}
        
        if torch.cuda.is_available():
            stats.update({
                'gpu_memory_allocated_gb': torch.cuda.memory_allocated() / (1024**3),
                'gpu_memory_reserved_gb': torch.cuda.memory_reserved() / (1024**3),
                'gpu_max_memory_allocated_gb': torch.cuda.max_memory_allocated() / (1024**3)
            })
        
        # Add MANGO memory stats
        if hasattr(self.mango_optimizer, 'get_memory_usage'):
            mango_stats = self.mango_optimizer.get_memory_usage()
            stats.update({f'mango_{k}': v for k, v in mango_stats.items()})
        
        # Add sharding stats
        sharding_stats = self.sharding_policy.get_sharding_statistics()
        stats.update({f'sharding_{k}': v for k, v in sharding_stats.items()})
        
        return stats


class MANGODeepSpeedEngine:
    """
    DeepSpeed integration with MANGO optimizer for ZeRO-3 support.
    
    Provides large-scale distributed training capabilities with
    MANGO compression and DeepSpeed ZeRO optimizations.
    """
    
    def __init__(
        self,
        model: nn.Module,
        mango_optimizer,
        deepspeed_config: Dict[str, Any]
    ):
        """
        Initialize MANGO DeepSpeed engine.
        
        Args:
            model: PyTorch model
            mango_optimizer: MANGO optimizer instance  
            deepspeed_config: DeepSpeed configuration dictionary
        """
        if not HAS_DEEPSPEED:
            raise ImportError("DeepSpeed not available. Install with: pip install deepspeed")
        
        self.base_model = model
        self.mango_optimizer = mango_optimizer
        self.deepspeed_config = deepspeed_config
        
        # Initialize DeepSpeed engine
        self.engine, self.optimizer, self.training_dataloader, self.lr_scheduler = \
            deepspeed.initialize(
                model=model,
                config=deepspeed_config,
                optimizer=mango_optimizer
            )
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("MANGO DeepSpeed engine initialized")
    
    def train_step(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Perform training step with DeepSpeed + MANGO.
        
        Args:
            inputs: Input batch
            targets: Target batch 
            criterion: Loss function
            
        Returns:
            Training metrics dictionary
        """
        # Forward pass
        outputs = self.engine(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass with DeepSpeed
        self.engine.backward(loss)
        
        # Optimizer step
        self.engine.step()
        
        # Collect metrics
        metrics = {
            'loss': loss.item(),
            'batch_size': inputs.size(0)
        }
        
        # Add MANGO compression statistics
        if hasattr(self.mango_optimizer, 'get_compression_stats'):
            compression_stats = self.mango_optimizer.get_compression_stats()
            if isinstance(compression_stats, dict) and 'error' not in compression_stats:
                metrics.update({
                    'compression_ratio': compression_stats.get('avg_compression_ratio', 1.0),
                    'compression_error': compression_stats.get('avg_compression_error', 0.0)
                })
        
        return metrics
    
    def save_checkpoint(self, save_dir: str, tag: Optional[str] = None):
        """Save DeepSpeed checkpoint with MANGO state."""
        # Save DeepSpeed checkpoint
        self.engine.save_checkpoint(save_dir, tag)
        
        # Save MANGO optimizer state separately
        if hasattr(self.mango_optimizer, 'state_dict'):
            mango_state_path = f"{save_dir}/mango_optimizer_state_{tag or 'latest'}.pt"
            torch.save(self.mango_optimizer.state_dict(), mango_state_path)
            self.logger.info(f"MANGO state saved to {mango_state_path}")
    
    def load_checkpoint(self, load_dir: str, tag: Optional[str] = None):
        """Load DeepSpeed checkpoint with MANGO state."""
        # Load DeepSpeed checkpoint
        _, client_state = self.engine.load_checkpoint(load_dir, tag)
        
        # Load MANGO optimizer state
        try:
            mango_state_path = f"{load_dir}/mango_optimizer_state_{tag or 'latest'}.pt"
            mango_state = torch.load(mango_state_path, map_location='cpu')
            self.mango_optimizer.load_state_dict(mango_state)
            self.logger.info(f"MANGO state loaded from {mango_state_path}")
        except FileNotFoundError:
            self.logger.warning("MANGO optimizer state not found, using default initialization")
        
        return client_state
    
    def get_memory_stats(self) -> Dict[str, float]:
        """Get comprehensive memory statistics."""
        stats = {}
        
        # DeepSpeed memory stats
        if hasattr(self.engine, 'memory_breakdown'):
            memory_breakdown = self.engine.memory_breakdown()
            stats.update(memory_breakdown)
        
        # MANGO memory stats
        if hasattr(self.mango_optimizer, 'get_memory_usage'):
            mango_stats = self.mango_optimizer.get_memory_usage()
            stats.update({f'mango_{k}': v for k, v in mango_stats.items()})
        
        return stats


def create_mango_distributed_trainer(
    model: nn.Module,
    mango_optimizer,
    training_config: Dict[str, Any]
) -> Union[MANGOFSDPWrapper, MANGODeepSpeedEngine]:
    """
    Factory function to create distributed trainer with MANGO optimization.
    
    Args:
        model: PyTorch model
        mango_optimizer: MANGO optimizer instance
        training_config: Training configuration
        
    Returns:
        Configured distributed trainer
    """
    distributed_backend = training_config.get('distributed_backend', 'fsdp')
    
    if distributed_backend.lower() == 'deepspeed':
        if not HAS_DEEPSPEED:
            raise ImportError("DeepSpeed not available. Install with: pip install deepspeed")
        
        deepspeed_config = training_config.get('deepspeed_config', {})
        return MANGODeepSpeedEngine(model, mango_optimizer, deepspeed_config)
    
    elif distributed_backend.lower() == 'fsdp':
        fsdp_config = training_config.get('fsdp_config', {})
        return MANGOFSDPWrapper(
            model, 
            mango_optimizer,
            **fsdp_config
        )
    
    else:
        raise ValueError(f"Unknown distributed backend: {distributed_backend}")


def get_default_fsdp_config() -> Dict[str, Any]:
    """Get default FSDP configuration optimized for MANGO."""
    return {
        'sharding_strategy': 'full_shard',
        'backward_prefetch': 'backward_pre',
        'mixed_precision': True,
        'auto_wrap_policy': None  # Will use transformer auto-wrap
    }


def get_default_deepspeed_config() -> Dict[str, Any]:
    """Get default DeepSpeed configuration optimized for MANGO."""
    return {
        "train_batch_size": 32,
        "gradient_accumulation_steps": 1,
        "fp16": {
            "enabled": True,
            "loss_scale": 0,
            "loss_scale_window": 1000,
            "hysteresis": 2,
            "min_loss_scale": 1
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": True
            },
            "offload_param": {
                "device": "cpu",
                "pin_memory": True
            },
            "overlap_comm": True,
            "contiguous_gradients": True,
            "sub_group_size": 1e9,
            "reduce_bucket_size": 5e8,
            "stage3_prefetch_bucket_size": 5e8,
            "stage3_param_persistence_threshold": 1e6,
            "stage3_max_live_parameters": 1e9,
            "stage3_max_reuse_distance": 1e9,
            "gather_16bit_weights_on_model_save": True
        },
        "gradient_clipping": 1.0,
        "wall_clock_breakdown": False
    }
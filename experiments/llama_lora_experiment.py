"""
LLaMA LoRA Fine-tuning Experiment with MANGO-LRQ

Implements comprehensive LLaMA fine-tuning experiments using:
- LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning
- MANGO-LRQ for gradient compression 
- 4-bit quantized base weights with bitsandbytes
- Distributed training support with FSDP/DeepSpeed
- Multi-objective energy-aware optimization
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    BitsAndBytesConfig, TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
import wandb
import time
import os
import json
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from collections import defaultdict
import argparse
import logging

# Import MANGO components
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mango.enhanced_optimizer import EnhancedMANGO
from mango.mango_lrq import CompressionConfig
from mango.memory_profiler import create_memory_profiler
from mango.power_monitor import PowerMonitor, MultiObjectiveReward
from mango.zero_utils import create_mango_distributed_trainer
from experiments.baseline_optimizers import get_baseline_optimizer


class LLaMALoRATrainer:
    """
    LLaMA LoRA trainer with MANGO-LRQ optimization.
    
    Supports efficient fine-tuning of large language models with:
    - Parameter-efficient LoRA adaptation
    - MANGO-LRQ gradient compression
    - Multi-objective optimization (loss, memory, energy, time)
    - Distributed training capabilities
    """
    
    def __init__(
        self,
        model_name: str = "meta-llama/Llama-2-7b-hf",
        optimizer_name: str = "enhanced_mango",
        config: Dict[str, Any] = None,
        use_wandb: bool = True,
        enable_distributed: bool = False
    ):
        """
        Initialize LLaMA LoRA trainer.
        
        Args:
            model_name: HuggingFace model name
            optimizer_name: Optimizer to use
            config: Training configuration
            use_wandb: Enable Weights & Biases logging
            enable_distributed: Enable distributed training
        """
        self.model_name = model_name
        self.optimizer_name = optimizer_name
        self.config = config or self._get_default_config()
        self.use_wandb = use_wandb
        self.enable_distributed = enable_distributed
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.tokenizer = None
        self.model = None
        self.optimizer = None
        self.distributed_trainer = None
        
        # Monitoring components
        self.power_monitor = None
        self.memory_profiler = None
        self.multi_objective_reward = None
        
        # Training metrics
        self.training_metrics = defaultdict(list)
        self.best_eval_loss = float('inf')
        
        # Initialize model and tokenizer
        self._initialize_model()
        self._initialize_optimizer()
        self._initialize_monitoring()
        
        if enable_distributed:
            self._initialize_distributed_training()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default training configuration."""
        return {
            # Model configuration
            'max_seq_length': 512,
            'load_in_4bit': True,
            'bnb_4bit_compute_dtype': 'float16',
            'bnb_4bit_use_double_quant': True,
            'bnb_4bit_quant_type': 'nf4',
            
            # LoRA configuration
            'lora_r': 16,
            'lora_alpha': 32,
            'lora_dropout': 0.1,
            'lora_target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
            
            # Training configuration
            'learning_rate': 2e-4,
            'num_epochs': 3,
            'batch_size': 4,
            'gradient_accumulation_steps': 4,
            'warmup_steps': 100,
            'weight_decay': 0.01,
            'max_grad_norm': 1.0,
            
            # MANGO-LRQ configuration
            'compression_rank': 4,
            'compression_bits_p': 4,
            'compression_bits_q': 8,
            'use_nf4_compression': True,
            'enable_amp': True,
            'enable_energy_monitoring': True,
            
            # Dataset configuration
            'dataset_name': 'alpaca',
            'dataset_config': None,
            'max_train_samples': 10000,
            'max_eval_samples': 1000,
            
            # Distributed training
            'distributed_backend': 'fsdp',  # or 'deepspeed'
            'enable_gradient_checkpointing': True,
            
            # Monitoring
            'eval_steps': 500,
            'save_steps': 1000,
            'logging_steps': 50,
            'output_dir': './llama_lora_outputs'
        }
    
    def _initialize_model(self):
        """Initialize LLaMA model with LoRA and quantization."""
        self.logger.info(f"Loading model: {self.model_name}")
        
        # Setup tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            padding_side="right",
            use_fast=False
        )
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Setup quantization config
        if self.config['load_in_4bit']:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, self.config['bnb_4bit_compute_dtype']),
                bnb_4bit_use_double_quant=self.config['bnb_4bit_use_double_quant'],
                bnb_4bit_quant_type=self.config['bnb_4bit_quant_type']
            )
        else:
            bnb_config = None
        
        # Load base model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto" if not self.enable_distributed else None,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.config.get('enable_amp', True) else torch.float32
        )
        
        # Enable gradient checkpointing
        if self.config.get('enable_gradient_checkpointing', True):
            self.model.gradient_checkpointing_enable()
        
        # Setup LoRA configuration
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=self.config['lora_r'],
            lora_alpha=self.config['lora_alpha'],
            lora_dropout=self.config['lora_dropout'],
            target_modules=self.config['lora_target_modules']
        )
        
        # Apply LoRA to model
        self.model = get_peft_model(self.model, lora_config)
        
        # Print model info
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        
        self.logger.info(f"Trainable parameters: {trainable_params:,}")
        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"Trainable ratio: {trainable_params/total_params:.4f}")
    
    def _initialize_optimizer(self):
        """Initialize MANGO or baseline optimizer."""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        if self.optimizer_name == "enhanced_mango":
            compression_config = CompressionConfig(
                rank=self.config['compression_rank'],
                bits_P=self.config['compression_bits_p'],
                bits_Q=self.config['compression_bits_q'],
                momentum_precision='fp16',
                use_nf4=self.config['use_nf4_compression'],
                error_feedback=True,
                variance_reduction=True,
                reference_steps=10
            )
            
            self.optimizer = EnhancedMANGO(
                trainable_params,
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay'],
                compression_config=compression_config,
                use_mango_lrq=True,
                use_tinyformer=True,
                enable_amp=self.config['enable_amp'],
                enable_profiling=True,
                profiler_output_dir=os.path.join(self.config['output_dir'], 'profiler')
            )
        else:
            self.optimizer = get_baseline_optimizer(
                self.optimizer_name,
                trainable_params,
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay']
            )
        
        self.logger.info(f"Initialized optimizer: {self.optimizer_name}")
    
    def _initialize_monitoring(self):
        """Initialize monitoring components."""
        # Memory profiler
        profiler_dir = os.path.join(self.config['output_dir'], 'profiler')
        os.makedirs(profiler_dir, exist_ok=True)
        self.memory_profiler = create_memory_profiler(profiler_dir)
        
        # Power monitor
        if self.config.get('enable_energy_monitoring', True):
            self.power_monitor = PowerMonitor(
                sampling_interval=0.1,
                enable_cpu_monitoring=True,
                enable_memory_monitoring=True
            )
            
            # Multi-objective reward
            self.multi_objective_reward = MultiObjectiveReward(
                power_monitor=self.power_monitor,
                loss_weight=1.0,
                memory_weight=0.1,
                energy_weight=0.05,
                time_weight=0.02
            )
        
        self.logger.info("Monitoring components initialized")
    
    def _initialize_distributed_training(self):
        """Initialize distributed training wrapper."""
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend='nccl')
        
        training_config = {
            'distributed_backend': self.config['distributed_backend'],
            'fsdp_config': {
                'mixed_precision': True,
                'sharding_strategy': 'full_shard'
            },
            'deepspeed_config': {
                'train_batch_size': self.config['batch_size'],
                'gradient_accumulation_steps': self.config['gradient_accumulation_steps'],
                'fp16': {'enabled': True},
                'zero_optimization': {'stage': 2}  # Stage 2 for LoRA
            }
        }
        
        self.distributed_trainer = create_mango_distributed_trainer(
            self.model, self.optimizer, training_config
        )
        
        self.logger.info(f"Distributed training initialized: {self.config['distributed_backend']}")
    
    def prepare_datasets(self) -> Tuple[DataLoader, DataLoader]:
        """Prepare training and evaluation datasets."""
        self.logger.info(f"Loading dataset: {self.config['dataset_name']}")
        
        if self.config['dataset_name'] == 'alpaca':
            # Load Alpaca dataset
            dataset = load_dataset("tatsu-lab/alpaca", split="train")
            
            def format_alpaca(example):
                if example['input']:
                    text = f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
                else:
                    text = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"
                return {'text': text}
            
            dataset = dataset.map(format_alpaca)
            
        elif self.config['dataset_name'] == 'dolly':
            # Load Dolly dataset
            dataset = load_dataset("databricks/databricks-dolly-15k", split="train")
            
            def format_dolly(example):
                context = f"\n\nContext: {example['context']}" if example['context'] else ""
                text = f"### Instruction:\n{example['instruction']}{context}\n\n### Response:\n{example['response']}"
                return {'text': text}
            
            dataset = dataset.map(format_dolly)
            
        else:
            raise ValueError(f"Unsupported dataset: {self.config['dataset_name']}")
        
        # Split dataset
        if len(dataset) > self.config['max_train_samples'] + self.config['max_eval_samples']:
            dataset = dataset.train_test_split(
                train_size=self.config['max_train_samples'],
                test_size=self.config['max_eval_samples'],
                seed=42
            )
            train_dataset = dataset['train']
            eval_dataset = dataset['test']
        else:
            # Use 90/10 split for smaller datasets
            dataset = dataset.train_test_split(test_size=0.1, seed=42)
            train_dataset = dataset['train']
            eval_dataset = dataset['test']
        
        # Tokenize datasets
        def tokenize_function(examples):
            outputs = self.tokenizer(
                examples['text'],
                truncation=True,
                padding=False,
                max_length=self.config['max_seq_length'],
                return_overflowing_tokens=False,
                return_length=False
            )
            return outputs
        
        train_dataset = train_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=train_dataset.column_names,
            desc="Tokenizing train dataset"
        )
        
        eval_dataset = eval_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=eval_dataset.column_names,
            desc="Tokenizing eval dataset"
        )
        
        # Create data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Create dataloaders
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            collate_fn=data_collator,
            num_workers=4,
            pin_memory=True
        )
        
        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            collate_fn=data_collator,
            num_workers=4,
            pin_memory=True
        )
        
        self.logger.info(f"Train samples: {len(train_dataset):,}")
        self.logger.info(f"Eval samples: {len(eval_dataset):,}")
        
        return train_dataloader, eval_dataloader
    
    def train_epoch(
        self,
        train_dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_metrics = defaultdict(float)
        
        total_batches = len(train_dataloader)
        start_time = time.time()
        
        for batch_idx, batch in enumerate(train_dataloader):
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Training step
            if self.distributed_trainer:
                # Use distributed trainer
                step_metrics = self.distributed_trainer.train_step(
                    batch['input_ids'],
                    batch['labels'],
                    nn.CrossEntropyLoss()
                )
            else:
                # Standard training step
                step_metrics = self._training_step(batch)
            
            # Accumulate metrics
            for k, v in step_metrics.items():
                epoch_metrics[k] += v
            
            # Multi-objective reward computation
            if self.multi_objective_reward and batch_idx % 10 == 0:
                memory_usage = self._get_current_memory_usage()
                training_time = time.time() - start_time
                
                reward, reward_components = self.multi_objective_reward.compute_reward(
                    step_metrics['loss'],
                    memory_usage,
                    training_time
                )
                
                # Update baselines
                self.multi_objective_reward.update_baselines(
                    step_metrics['loss'],
                    memory_usage,
                    training_time
                )
            
            # Logging
            if batch_idx % self.config['logging_steps'] == 0:
                avg_loss = epoch_metrics['loss'] / (batch_idx + 1)
                memory_gb = self._get_current_memory_usage()
                
                self.logger.info(
                    f"Epoch {epoch}, Step {batch_idx}/{total_batches}: "
                    f"Loss={avg_loss:.4f}, Memory={memory_gb:.2f}GB"
                )
                
                # Log compression stats
                if hasattr(self.optimizer, 'get_compression_stats'):
                    comp_stats = self.optimizer.get_compression_stats()
                    if isinstance(comp_stats, dict) and 'error' not in comp_stats:
                        self.logger.info(
                            f"Compression: {comp_stats.get('avg_compression_ratio', 1.0):.2f}x ratio, "
                            f"{comp_stats.get('avg_compression_error', 0.0):.6f} error"
                        )
                
                # Wandb logging
                if self.use_wandb:
                    log_dict = {
                        'train_loss': step_metrics['loss'],
                        'learning_rate': self._get_current_lr(),
                        'memory_gb': memory_gb,
                        'epoch': epoch,
                        'step': batch_idx
                    }
                    
                    # Add compression stats
                    if hasattr(self.optimizer, 'get_compression_stats'):
                        comp_stats = self.optimizer.get_compression_stats()
                        if isinstance(comp_stats, dict) and 'error' not in comp_stats:
                            log_dict.update({
                                'compression_ratio': comp_stats.get('avg_compression_ratio', 1.0),
                                'compression_error': comp_stats.get('avg_compression_error', 0.0)
                            })
                    
                    # Add reward components
                    if self.multi_objective_reward and 'reward_components' in locals():
                        log_dict.update({f'reward_{k}': v for k, v in reward_components.items()})
                    
                    wandb.log(log_dict)
        
        # Calculate epoch averages
        epoch_time = time.time() - start_time
        for k in epoch_metrics:
            epoch_metrics[k] /= total_batches
        epoch_metrics['epoch_time'] = epoch_time
        
        return dict(epoch_metrics)
    
    def _training_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform single training step."""
        self.optimizer.zero_grad()
        
        # Forward pass
        outputs = self.model(**batch)
        loss = outputs.loss
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if self.config['max_grad_norm'] > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['max_grad_norm']
            )
        
        # Optimizer step
        self.optimizer.step()
        
        return {'loss': loss.item()}
    
    def evaluate(
        self,
        eval_dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """Evaluate model."""
        self.model.eval()
        eval_loss = 0.0
        eval_steps = 0
        
        with torch.no_grad():
            for batch in eval_dataloader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                outputs = self.model(**batch)
                eval_loss += outputs.loss.item()
                eval_steps += 1
        
        avg_eval_loss = eval_loss / eval_steps
        
        self.logger.info(f"Evaluation: Loss={avg_eval_loss:.4f}")
        
        # Wandb logging
        if self.use_wandb:
            wandb.log({
                'eval_loss': avg_eval_loss,
                'epoch': epoch
            })
        
        return {'eval_loss': avg_eval_loss}
    
    def run_experiment(self) -> Dict[str, Any]:
        """Run complete LLaMA LoRA experiment."""
        self.logger.info("Starting LLaMA LoRA experiment")
        
        # Initialize wandb
        if self.use_wandb:
            wandb.init(
                project="mango-llama-lora",
                config=self.config,
                name=f"{self.optimizer_name}_r{self.config['lora_r']}"
            )
        
        # Start monitoring
        if self.power_monitor:
            self.power_monitor.start_monitoring()
        
        # Prepare datasets
        train_dataloader, eval_dataloader = self.prepare_datasets()
        
        # Training loop
        results = {
            'model_name': self.model_name,
            'optimizer': self.optimizer_name,
            'config': self.config,
            'epoch_results': [],
            'final_metrics': {}
        }
        
        for epoch in range(1, self.config['num_epochs'] + 1):
            # Train
            train_metrics = self.train_epoch(train_dataloader, epoch)
            
            # Evaluate
            eval_metrics = self.evaluate(eval_dataloader, epoch)
            
            # Combine metrics
            epoch_result = {**train_metrics, **eval_metrics, 'epoch': epoch}
            results['epoch_results'].append(epoch_result)
            
            # Save best model
            if eval_metrics['eval_loss'] < self.best_eval_loss:
                self.best_eval_loss = eval_metrics['eval_loss']
                self._save_model(f"best_model_epoch_{epoch}")
            
            # Save periodic checkpoint
            if epoch % (self.config['num_epochs'] // 2) == 0:
                self._save_model(f"checkpoint_epoch_{epoch}")
        
        # Final results
        results['final_metrics'] = {
            'best_eval_loss': self.best_eval_loss,
            'final_train_loss': results['epoch_results'][-1]['loss'],
            'final_eval_loss': results['epoch_results'][-1]['eval_loss'],
            'total_epochs': self.config['num_epochs']
        }
        
        # Memory and power statistics
        if self.memory_profiler:
            memory_report_path = self.memory_profiler.save_report('llama_lora_memory_report.json')
            results['memory_report_path'] = memory_report_path
        
        if self.power_monitor:
            power_stats = self.power_monitor.get_power_statistics()
            results['power_statistics'] = power_stats
            
            # Export power data
            power_csv_path = os.path.join(self.config['output_dir'], 'power_data.csv')
            self.power_monitor.export_power_data(power_csv_path)
            results['power_data_path'] = power_csv_path
            
            # Stop monitoring
            self.power_monitor.stop_monitoring()
        
        # Compression statistics
        if hasattr(self.optimizer, 'get_compression_stats'):
            final_compression_stats = self.optimizer.get_compression_stats()
            if isinstance(final_compression_stats, dict) and 'error' not in final_compression_stats:
                results['final_compression_stats'] = final_compression_stats
        
        # Save results
        results_path = os.path.join(self.config['output_dir'], 'experiment_results.json')
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Finish wandb
        if self.use_wandb:
            wandb.finish()
        
        self.logger.info(f"Experiment completed. Results saved to {results_path}")
        return results
    
    def _save_model(self, checkpoint_name: str):
        """Save model checkpoint."""
        save_path = os.path.join(self.config['output_dir'], checkpoint_name)
        os.makedirs(save_path, exist_ok=True)
        
        # Save LoRA weights
        self.model.save_pretrained(save_path)
        
        # Save tokenizer
        self.tokenizer.save_pretrained(save_path)
        
        # Save optimizer state
        optimizer_path = os.path.join(save_path, 'optimizer_state.pt')
        torch.save(self.optimizer.state_dict(), optimizer_path)
        
        self.logger.info(f"Model saved to {save_path}")
    
    def _get_current_memory_usage(self) -> float:
        """Get current GPU memory usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024**3)
        return 0.0
    
    def _get_current_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']


def main():
    """Main function for LLaMA LoRA experiments."""
    parser = argparse.ArgumentParser(description='LLaMA LoRA Fine-tuning with MANGO-LRQ')
    
    parser.add_argument('--model', type=str, default='meta-llama/Llama-2-7b-hf',
                       help='LLaMA model name')
    parser.add_argument('--optimizer', type=str, default='enhanced_mango',
                       choices=['enhanced_mango', 'adamw', 'adafactor'],
                       help='Optimizer to use')
    parser.add_argument('--dataset', type=str, default='alpaca',
                       choices=['alpaca', 'dolly'],
                       help='Dataset to use')
    parser.add_argument('--lora-r', type=int, default=16,
                       help='LoRA rank')
    parser.add_argument('--lora-alpha', type=int, default=32,
                       help='LoRA alpha')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=2e-4,
                       help='Learning rate')
    parser.add_argument('--num-epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--compression-rank', type=int, default=4,
                       help='MANGO-LRQ compression rank')
    parser.add_argument('--compression-bits', type=int, default=4,
                       help='MANGO-LRQ compression bits')
    parser.add_argument('--output-dir', type=str, default='./llama_lora_outputs',
                       help='Output directory')
    parser.add_argument('--disable-wandb', action='store_true',
                       help='Disable Weights & Biases logging')
    parser.add_argument('--enable-distributed', action='store_true',
                       help='Enable distributed training')
    parser.add_argument('--max-train-samples', type=int, default=10000,
                       help='Maximum training samples')
    
    args = parser.parse_args()
    
    # Create configuration
    config = {
        # Model configuration
        'max_seq_length': 512,
        'load_in_4bit': True,
        'bnb_4bit_compute_dtype': 'float16',
        'bnb_4bit_use_double_quant': True,
        'bnb_4bit_quant_type': 'nf4',
        
        # LoRA configuration
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_alpha,
        'lora_dropout': 0.1,
        'lora_target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        
        # Training configuration
        'learning_rate': args.learning_rate,
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'gradient_accumulation_steps': 4,
        'warmup_steps': 100,
        'weight_decay': 0.01,
        'max_grad_norm': 1.0,
        
        # MANGO-LRQ configuration
        'compression_rank': args.compression_rank,
        'compression_bits_p': args.compression_bits,
        'compression_bits_q': max(args.compression_bits, 8),  # Q matrix needs more precision
        'use_nf4_compression': True,
        'enable_amp': True,
        'enable_energy_monitoring': True,
        
        # Dataset configuration
        'dataset_name': args.dataset,
        'max_train_samples': args.max_train_samples,
        'max_eval_samples': min(1000, args.max_train_samples // 10),
        
        # Output
        'output_dir': args.output_dir,
        'logging_steps': 50,
        'eval_steps': 500,
        'save_steps': 1000
    }
    
    print(f"Running LLaMA LoRA experiment with config: {config}")
    
    # Initialize trainer
    trainer = LLaMALoRATrainer(
        model_name=args.model,
        optimizer_name=args.optimizer,
        config=config,
        use_wandb=not args.disable_wandb,
        enable_distributed=args.enable_distributed
    )
    
    # Run experiment
    results = trainer.run_experiment()
    
    print("\nExperiment completed!")
    print(f"Best eval loss: {results['final_metrics']['best_eval_loss']:.4f}")
    
    if 'final_compression_stats' in results:
        comp_stats = results['final_compression_stats']
        print(f"Final compression ratio: {comp_stats.get('avg_compression_ratio', 1.0):.2f}x")
        print(f"Final compression error: {comp_stats.get('avg_compression_error', 0.0):.6f}")
    
    if 'power_statistics' in results:
        power_stats = results['power_statistics']
        total_energy = power_stats['energy']['total_kwh']
        print(f"Total energy consumption: {total_energy:.4f} kWh")
    
    return results


if __name__ == "__main__":
    main()
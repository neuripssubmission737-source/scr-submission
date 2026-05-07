import time
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from transformers import get_linear_schedule_with_warmup
import hydra
import torch
from multiguide.helpers import PROJECT_ROOT
from multiguide.dataset.helpers import get_vocab_size
from multiguide.training.helpers import get_data_loaders, setup_wandb, \
                                      construct_model, \
                                      train_property_predictor_epoch, \
                                      save_checkpoint, evaluate_property_predictor
from multiguide.evaluation.helpers import get_translator_model
from multiguide.onmt.onmt_generator_wrapper import ONMTGeneratorWrapper

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@hydra.main(config_path='../configs', config_name='config.yaml')
def train_property_predictor(config):
    assert not config.classifier_guidance.train.with_old_predictor or config.classifier_guidance.train.old_predictor_checkpoint_path is not None, \
        'old predictor checkpoint path is required if with_old_predictor is true'
    if config.classifier_guidance.train.model_log_var:
        assert config.classifier_guidance.train.loss=='nll', \
            f'Should have nll loss if model_log_var is true, got {config.classifier_guidance.train.loss}'
    else:
        assert config.classifier_guidance.train.loss=='mse' or config.classifier_guidance.train.loss=='ce', \
            f'Should have mse loss if model_log_var is false, got {config.classifier_guidance.train.loss}'
    print('Starting training for classifier_guidance: ', config.classifier_guidance)
    print(f'Batch sizes: {config.classifier_guidance.dataset.batch_sizes}')
    print(f'device: {device}')
    print(f'num_epochs: {config.classifier_guidance.train.num_epochs}')
    run = setup_wandb(config)
    print('Loading data...')
    start_time = time.time()
    train_loader, val_loader, target_mean, target_std, ce_class_weights = get_data_loaders(config)
    print(f'Time taken to construct datasets: {time.time() - start_time}')
    print('Constructing model...')
    start_time = time.time()
    vocab_size = get_vocab_size(config)
    print(f'Vocab size: {vocab_size}')
    model = construct_model(config, vocab_size)
    model = model.to(device)
    print(f'Time taken to construct model: {time.time() - start_time}')
    print(f'config.classifier_guidance.train.with_ranking_loss: {config.classifier_guidance.train.with_ranking_loss}')
    if config.classifier_guidance.train.with_ranking_loss or config.classifier_guidance.eval.with_ranking_loss:
        print('Constructing onmt generator wrapper...')
        onmt_model_dir = os.path.dirname(config.classifier_guidance.onmt_checkpoint_path)
        onmt_translator = get_translator_model(model_dir=onmt_model_dir)
        onmt_generator_wrapper = ONMTGeneratorWrapper(onmt_translator.model, onmt_translator.fields, device)
        print(f'Time taken to construct onmt generator wrapper: {time.time() - start_time}')
    else:
        onmt_generator_wrapper = None
        print('No onmt generator wrapper constructed')
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config.classifier_guidance.train.learning_rate,
                                 weight_decay=config.classifier_guidance.train.weight_decay)
    if config.classifier_guidance.train.scheduler=='reduce_on_plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.2, patience=3, verbose=True
        ) if config.classifier_guidance.train.use_scheduler else None
    elif config.classifier_guidance.train.scheduler=='linear_warmup':
        num_training_steps = len(train_loader) * config.classifier_guidance.train.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * num_training_steps),  # 10% warmup
            num_training_steps=num_training_steps
        ) if config.classifier_guidance.train.use_scheduler else None
    else:
        scheduler = None
        print('No scheduler constructed')
    # if resume, load the model from the checkpoint
    if config.classifier_guidance.train.resume and config.classifier_guidance.train.resume_path is not None:
        checkpoint_path = os.path.join(PROJECT_ROOT,
                                        config.classifier_guidance.train.resume_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        # TODO: check what else is in the checkpoint file
        start_epoch = checkpoint['epoch']
        print(f'Resuming training from epoch {start_epoch}')
    else:
        start_epoch = 0
    # save the target mean and std
    print('Starting training....')
    print(f'ce_class_weights: {ce_class_weights}')
    for epoch in range(start_epoch, config.classifier_guidance.train.num_epochs):
        train_property_predictor_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            target_mean=target_mean,
            target_std=target_std,
            config=config,
            device=device,
            epoch=epoch,
            scheduler=scheduler,
            run=run,
            onmt_generator_wrapper=onmt_generator_wrapper,
            ce_class_weights=ce_class_weights
        )
        if epoch % config.classifier_guidance.train.eval_interval == 0:
            print(f'======= Evaluating at epoch {epoch}, val loade length {len(val_loader)} =======')
            metrics = evaluate_property_predictor(
                model=model,
                val_loader=val_loader,
                target_mean=target_mean,
                target_std=target_std,
                config=config,
                run=run,
                epoch=epoch,
                scheduler=scheduler,
                device=device,
                onmt_generator_wrapper=onmt_generator_wrapper,
                ce_class_weights=ce_class_weights
            )
            # Save checkpoint with model, optimizer, and scheduler states
            save_checkpoint(config, run, model, optimizer, scheduler, epoch, target_mean, target_std, metrics)
    if config.general.wandb.mode == 'enabled':
        run.finish()

if __name__=='__main__':
    train_property_predictor()
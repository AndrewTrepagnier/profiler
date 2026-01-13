"""
This is a standalone reference of the profiling wrapper created for HIPPYNN.
It wraps PyTorch's autograd profiler to make performance analysis simple.

Original context: https://github.com/lanl/hippynn/issues/127

Much of the code is replicated from LANL/HIPPYNN library with the addition of my profiler

"""

import torch


def setup_and_profile(
    training_modules,
    database,
    setup_params,
    profile_epochs: int = 3,
    batches_per_epoch: int = 5,
    trace_file: str = "profile_trace.json",
):
    """
    Profile training for performance analysis.

    Drop-in replacement for setup_and_train() that runs a short profiled
    training loop instead of full training.

    Args:
        training_modules: Tuple of (model, loss, evaluator) from assemble_for_training()
        database: HIPPYNN Database object with train/valid/test splits
        setup_params: SetupParams with optimizer, batch_size, learning_rate, etc.
        profile_epochs: Number of epochs to profile (default: 3)
        batches_per_epoch: Batches per epoch to profile (default: 5)
        trace_file: Output filename for Chrome trace (default: "profile_trace.json")

    Returns:
        Path to the saved trace file
    """
    
    
    from hippynn.experiment.routines import setup_training
    from hippynn.experiment.step_functions import get_step_function
    
   
    if setup_params.max_epochs > profile_epochs:
        print(f"Note: setup_and_profile uses {profile_epochs} epochs for profiling "
              f"(your setting of {setup_params.max_epochs} epochs is temporarily ignored). "
              f"This provides enough data to analyze performance without excessive runtime.")
    
    
    training_modules, controller, metric_tracker = setup_training(
        training_modules=training_modules,
        setup_params=setup_params,
    )
    
    model, loss, evaluator = training_modules
    
   
    if not database.splitting_completed:
        raise ValueError("Database has not been split. Please split the database before profiling.")
    
    
    database.inputs = evaluator.db_info['inputs']
    database.targets = evaluator.db_info['targets']
    
    
    n_inputs = len(database.inputs)
    n_targets = len(database.targets)
    device = evaluator.model_device
    optimizer = controller.optimizer
    step_function = get_step_function(optimizer)
    
    use_cuda = (device.type == "cuda")
    
    print(f"Profiling {profile_epochs} epochs x {batches_per_epoch} batches on {device}")
    
    #Wrap training loop in PyTorch's profiler context manager
    with torch.autograd.profiler.profile(
        enabled=True,
        use_cuda=use_cuda,
        record_shapes=True,
        with_stack=True,
    ) as prof:
        
        for epoch in range(profile_epochs):
            model.train()
            train_gen = database.make_generator("train", "train", batch_size=controller.batch_size)
            
            for batch_idx, batch in enumerate(train_gen):
                if batch_idx >= batches_per_epoch:
                    break
                
                
                batch = [item.to(device=device, non_blocking=True) for item in batch]
                batch_inputs = batch[:n_inputs]
                batch_targets = batch[-n_targets:]
                batch_targets = [x.requires_grad_(False) for x in batch_targets]
                
                
                batch_model_outputs = step_function(optimizer, model, loss, batch_inputs, batch_targets)
                del batch_model_outputs
    
    
    prof.export_chrome_trace(trace_file)
    
    
    print(f"\nProfile saved to: {trace_file}")
    print("Open chrome://tracing in Chrome to visualize.")
    print("For guidance: https://hippynn.readthedocs.io/en/latest/examples/profiling.html\n")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
    
    return trace_file


def minimal_profiler_example():
    """
    Stripped-down example showing just the PyTorch profiler mechanics.
    """
    import torch
    import torch.nn as nn
    
    # Simple model
    model = nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, 10),
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    
    # Fake data
    inputs = torch.randn(32, 100)
    targets = torch.randn(32, 10)
    
    print("Running minimal profiler example...")
    
    # THE PROFILER CONTEXT MANAGER
    with torch.autograd.profiler.profile(
        enabled=True,
        use_cuda=torch.cuda.is_available(),
        record_shapes=True,
        with_stack=True,
    ) as prof:
        
        # A few training steps
        for step in range(5):
            optimizer.zero_grad()
            output = model(inputs)
            loss = loss_fn(output, targets)
            loss.backward()
            optimizer.step()
    prof.export_chrome_trace("minimal_trace.json")
    print("\nTrace saved to: minimal_trace.json")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))


if __name__ == "__main__":
    
    minimal_profiler_example()

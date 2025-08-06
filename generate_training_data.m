function [training_data, validation_data] = generate_training_data(sys_ss, params)
% GENERATE_TRAINING_DATA - Generates training data for NN controller
% Creates diverse reference signals and corresponding control actions
%
% Inputs:
%   sys_ss - State-space plant model
%   params - Training parameters structure
%
% Returns:
%   training_data - Structure with training sequences
%   validation_data - Structure with validation sequences

    if nargin < 2
        % Default parameters
        params.total_time = 20;         
        params.dt = 0.02;              
        params.sequence_length = 30;    
        params.n_sequences = 1000;     
        params.val_ratio = 0.2;        
    end
    
    % Time vector
    t = 0:params.dt:params.total_time;
    n_samples = length(t);
    
    fprintf('Generating training data...\n');
    fprintf('Total samples: %d\n', n_samples);
    fprintf('Sequence length: %d\n', params.sequence_length);
    
    % Initialize storage
    all_references = [];
    all_outputs = [];
    all_controls = [];
    
    % Generate multiple types of reference signals
    ref_types = {'step', 'ramp', 'sine', 'chirp', 'random', 'multi_step'};
    
    for ref_type = ref_types
        [ref_signals, control_signals, output_signals] = generate_signal_type(ref_type{1}, t, sys_ss, params);
        
        all_references = [all_references; ref_signals];
        all_controls = [all_controls; control_signals];
        all_outputs = [all_outputs; output_signals];
    end
    
    % Create sequences for LSTM training
    [train_sequences, val_sequences] = create_sequences(all_references, all_controls, all_outputs, params);
    
    % Package training data
    training_data.input_sequences = train_sequences.input;
    training_data.target_sequences = train_sequences.target;
    training_data.reference_sequences = train_sequences.reference;
    training_data.params = params;
    
    % Package validation data
    validation_data.input_sequences = val_sequences.input;
    validation_data.target_sequences = val_sequences.target;
    validation_data.reference_sequences = val_sequences.reference;
    
    fprintf('Training sequences: %d\n', size(training_data.input_sequences, 3));
    fprintf('Validation sequences: %d\n', size(validation_data.input_sequences, 3));
    
    % Save data
    save('training_data.mat', 'training_data', 'validation_data');
    fprintf('Training data saved to training_data.mat\n');
end

function [ref_signals, control_signals, output_signals] = generate_signal_type(signal_type, t, sys_ss, params)
    % Generate different types of reference signals and simulate responses
    
    n_variants = 8;
    dt = t(2) - t(1);
    
    ref_signals = zeros(n_variants, length(t));
    control_signals = zeros(n_variants, length(t));
    output_signals = zeros(n_variants, length(t));
    
    for i = 1:n_variants
        switch signal_type
            case 'step'
                % Step signals with random amplitudes and timing
                amp = 0.5 + 1.5*rand(); % Amplitude 0.5 to 2.0
                step_time = 1 + 5*rand(); % Step at 1-6 seconds
                ref_signals(i, t >= step_time) = amp;
                
            case 'ramp'
                % Ramp signals with random slopes
                slope = 0.2 + 0.6*rand(); % Slope 0.2 to 0.8
                start_time = 0.5 + 2*rand(); % Start at 0.5-2.5 seconds
                ramp_idx = t >= start_time;
                ref_signals(i, ramp_idx) = slope * (t(ramp_idx) - start_time);
                
            case 'sine'
                % Sinusoidal signals with random frequency and amplitude
                freq = 0.1 + 0.3*rand(); % Frequency 0.1 to 0.4 Hz
                amp = 0.5 + 1.0*rand(); % Amplitude 0.5 to 1.5
                phase = 2*pi*rand(); % Random phase
                ref_signals(i, :) = amp * sin(2*pi*freq*t + phase);
                
            case 'chirp'
                % Chirp signals (frequency sweep)
                f0 = 0.02 + 0.08*rand(); % Start frequency
                f1 = 0.2 + 0.3*rand(); % End frequency
                amp = 0.5 + 1.0*rand(); % Amplitude
                ref_signals(i, :) = amp * chirp(t, f0, t(end), f1);
                
            case 'random'
                % Filtered random signals
                noise = randn(size(t));
                % Low-pass filter to make it realistic
                [b, a] = butter(3, 0.15); % 3rd order Butterworth
                ref_signals(i, :) = filter(b, a, noise);
                ref_signals(i, :) = ref_signals(i, :) / std(ref_signals(i, :)); % Normalize
                
            case 'multi_step'
                % Multiple step changes
                n_steps = 2 + randi(2); % 2-3 steps
                step_times = sort(rand(1, n_steps) * t(end) * 0.8);
                step_values = 0.5 + 1.5*rand(1, n_steps);
                
                current_val = 0;
                for j = 1:n_steps
                    step_idx = find(t >= step_times(j), 1);
                    ref_signals(i, step_idx:end) = step_values(j);
                end
        end
        
        % Simulate plant response with PID controller to generate training data
        [control_signals(i, :), output_signals(i, :)] = simulate_with_pid(ref_signals(i, :), sys_ss, dt);
    end
end

function [control_signal, output_signal] = simulate_with_pid(reference, sys_ss, dt)
    % Simulate plant with PID controller to generate training control signals
    
    % PID parameters (tuned for the plant)
    Kp = 8.0;
    Ki = 2.0;
    Kd = 1.0;
    
    % Initialize
    n_samples = length(reference);
    output_signal = zeros(1, n_samples);
    control_signal = zeros(1, n_samples);
    
    % PID controller states
    integral = 0;
    prev_error = 0;
    
    % Plant states (assuming 2nd order system)
    x = zeros(size(sys_ss.A, 1), 1);
    
    for k = 1:n_samples
        % Current error
        error = reference(k) - output_signal(k);
        
        % PID computation
        integral = integral + error * dt;
        derivative = (error - prev_error) / dt;
        control_signal(k) = Kp*error + Ki*integral + Kd*derivative;
        
        % Saturate control signal
        control_signal(k) = max(-10, min(10, control_signal(k)));
        
        % Update plant (discrete-time simulation)
        if k < n_samples
            x_next = (eye(size(sys_ss.A)) + sys_ss.A*dt) * x + sys_ss.B * control_signal(k) * dt;
            output_signal(k+1) = sys_ss.C * x_next + sys_ss.D * control_signal(k);
            x = x_next;
        end
        
        prev_error = error;
    end
end

function [train_seq, val_seq] = create_sequences(references, controls, outputs, params)
    % Create sequential data for LSTM training
    
    seq_len = params.sequence_length;
    n_total = size(references, 1);
    samples_per_seq = size(references, 2);
    
    % Calculate number of sequences per trajectory
    seqs_per_traj = samples_per_seq - seq_len + 1;
    total_sequences = n_total * seqs_per_traj;
    
    fprintf('Creating sequences...\n');
    fprintf('  Total sequences: %d\n', total_sequences);
    
    % Limit to 20000 sequences
    memory_limit = 20000;
    if total_sequences > memory_limit
        subsample_ratio = memory_limit / total_sequences;
        fprintf('  Subsampling to %d sequences\n', memory_limit);
        total_sequences = memory_limit;
    else
        subsample_ratio = 1.0;
    end
    
    % Initialize sequence arrays
    input_seqs = zeros(3, seq_len, total_sequences, 'single');
    target_seqs = zeros(1, seq_len, total_sequences, 'single');
    ref_seqs = zeros(1, seq_len, total_sequences, 'single');
    
    seq_idx = 1;
    sequences_added = 0;
    
    for traj = 1:n_total
        for start_idx = 1:(samples_per_seq - seq_len + 1)
            % Subsample if needed
            if subsample_ratio < 1.0 && rand() > subsample_ratio
                continue;
            end
            
            if sequences_added >= total_sequences
                break;
            end
            
            end_idx = start_idx + seq_len - 1;
            
            % Extract sequences
            ref_seq = references(traj, start_idx:end_idx);
            out_seq = outputs(traj, start_idx:end_idx);
            ctrl_seq = controls(traj, start_idx:end_idx);
            
            % Calculate error
            error_seq = ref_seq - out_seq;
            
            % Store sequences (input: [error, output, previous_control])
            input_seqs(1, :, seq_idx) = single(error_seq);
            input_seqs(2, :, seq_idx) = single(out_seq);
            if start_idx > 1
                input_seqs(3, :, seq_idx) = single(controls(traj, start_idx-1:end_idx-1));
            else
                input_seqs(3, :, seq_idx) = single([0, controls(traj, start_idx:end_idx-1)]);
            end
            
            target_seqs(1, :, seq_idx) = single(ctrl_seq);
            ref_seqs(1, :, seq_idx) = single(ref_seq);
            
            seq_idx = seq_idx + 1;
            sequences_added = sequences_added + 1;
        end
        
        if sequences_added >= total_sequences
            break;
        end
    end
    
    % Trim arrays to actual size
    if sequences_added < total_sequences
        input_seqs = input_seqs(:, :, 1:sequences_added);
        target_seqs = target_seqs(:, :, 1:sequences_added);
        ref_seqs = ref_seqs(:, :, 1:sequences_added);
        total_sequences = sequences_added;
    end
    
    % Split into training and validation
    n_train = round(total_sequences * (1 - params.val_ratio));
    
    % Shuffle sequences
    perm = randperm(total_sequences);
    
    train_seq.input = input_seqs(:, :, perm(1:n_train));
    train_seq.target = target_seqs(:, :, perm(1:n_train));
    train_seq.reference = ref_seqs(:, :, perm(1:n_train));
    
    val_seq.input = input_seqs(:, :, perm(n_train+1:end));
    val_seq.target = target_seqs(:, :, perm(n_train+1:end));
    val_seq.reference = ref_seqs(:, :, perm(n_train+1:end));
end 
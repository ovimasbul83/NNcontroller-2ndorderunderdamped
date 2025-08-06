%% MEMORY_SETTINGS - Adjust training data parameters for your system
% Use this script to customize memory usage based on your system capabilities
%
% MEMORY USAGE GUIDE:
% - Light (4-8 GB RAM): Use default settings
% - Medium (8-16 GB RAM): Increase total_time to 80s, n_variants to 30
% - Heavy (16+ GB RAM): Increase total_time to 100s, n_variants to 50

function params = memory_settings(setting)
    % MEMORY_SETTINGS - Configure parameters based on system capability
    %
    % Input:
    %   setting - 'light', 'medium', 'heavy', or 'custom'
    %
    % Output:
    %   params - Structure with optimized parameters
    
    if nargin < 1
        setting = 'light';
    end
    
    switch lower(setting)
        case 'light'
            % For systems with 4-8 GB RAM
            params.total_time = 30;         % 30 seconds
            params.n_variants = 15;         % 15 variants per signal type
            params.memory_limit = 5e5;      % 500K sequences max
            params.sequence_length = 40;    % Shorter sequences
            
        case 'medium'
            % For systems with 8-16 GB RAM
            params.total_time = 50;         % 50 seconds (default)
            params.n_variants = 20;         % 20 variants per signal type
            params.memory_limit = 1e6;      % 1M sequences max
            params.sequence_length = 50;    % Default sequences
            
        case 'heavy'
            % For systems with 16+ GB RAM
            params.total_time = 80;         % 80 seconds
            params.n_variants = 35;         % 35 variants per signal type
            params.memory_limit = 2e6;      % 2M sequences max
            params.sequence_length = 60;    % Longer sequences
            
        case 'custom'
            % Custom settings - modify as needed
            params.total_time = 40;
            params.n_variants = 25;
            params.memory_limit = 8e5;
            params.sequence_length = 45;
            
        otherwise
            error('Setting must be: light, medium, heavy, or custom');
    end
    
    % Common parameters
    params.dt = 0.01;
    params.val_ratio = 0.2;
    
    % Display selected configuration
    fprintf('Memory Configuration: %s\n', upper(setting));
    fprintf('  Simulation time: %d seconds\n', params.total_time);
    fprintf('  Variants per signal: %d\n', params.n_variants);
    fprintf('  Sequence length: %d\n', params.sequence_length);
    fprintf('  Memory limit: %d sequences\n', params.memory_limit);
    
    % Estimate memory usage
    estimated_sequences = 6 * params.n_variants * (params.total_time/params.dt - params.sequence_length + 1);
    actual_sequences = min(estimated_sequences, params.memory_limit);
    memory_gb = actual_sequences * 3 * params.sequence_length * 4 / 1e9; % Single precision
    
    fprintf('  Estimated memory: %.2f GB\n', memory_gb);
    
    if memory_gb > 4
        warning('High memory usage detected! Consider using a lighter setting.');
    end
end

%% USAGE EXAMPLES:

% % For low-memory systems:
% custom_params = memory_settings('light');
% [training_data, validation_data] = generate_training_data(sys_ss, custom_params);

% % For high-memory systems:
% custom_params = memory_settings('heavy');
% [training_data, validation_data] = generate_training_data(sys_ss, custom_params);

%% MANUAL CUSTOMIZATION:
% If you want to manually set parameters, modify generate_training_data.m:
% 
% Line ~71: n_variants = 20;     % Change this number
% Line ~15: total_time = 50;     % Change this number
% Line ~18: memory_limit = 1e6;  % Change this number in create_sequences function

%% TROUBLESHOOTING:
% If you still get "Out of memory" errors:
% 1. Restart MATLAB to clear memory
% 2. Close other applications
% 3. Use 'light' settings
% 4. Reduce n_variants further in generate_training_data.m
% 5. Consider using MATLAB's Parallel Computing Toolbox with distributed arrays 
function output = nn_controller_simulink(reference, plant_output, control_prev)
% NN_CONTROLLER_SIMULINK - Neural network controller for Simulink
% This function is called by Simulink to compute control signals
%
% Inputs:
%   reference - Reference signal
%   plant_output - Current plant output
%   control_prev - Previous control signal
%
% Output:
%   output - Control signal

    % Persistent variables to maintain state between calls
    persistent net sequence_buffer buffer_size initialized
    
    % Initialize on first call
    if isempty(initialized)
        % Load trained network
        try
            load_data = load('trained_nn_controller.mat');
            net = load_data.net;
            buffer_size = 30; % UPDATED to match fast training sequence length
            sequence_buffer = zeros(3, buffer_size); % [error, output, control]
            initialized = true;
            fprintf('Neural network controller loaded successfully (sequence length: %d)\n', buffer_size);
        catch ME
            warning('Could not load trained network: %s', ME.message);
            output = 0;
            return;
        end
    end
    
    % Calculate current error
    error = reference - plant_output;
    
    % Update sequence buffer (shift left and add new data)
    sequence_buffer(:, 1:end-1) = sequence_buffer(:, 2:end);
    sequence_buffer(1, end) = error;        % Error
    sequence_buffer(2, end) = plant_output; % Plant output
    sequence_buffer(3, end) = control_prev; % Previous control
    
    % Predict using neural network
    try
        % Reshape for network input (features x sequence_length x batch_size)
        input_seq = reshape(sequence_buffer, [3, buffer_size, 1]);
        
        % Get prediction from network
        prediction = predict(net, input_seq);
        
        % Handle cell array output (for LSTM)
        if iscell(prediction)
            prediction = prediction{1};
        end
        
        % Extract the last prediction (current time step)
        if size(prediction, 2) > 1
            output = prediction(1, end); % Last time step
        else
            output = prediction(1, 1);   % Single output
        end
        
        % Apply control constraints
        output = max(-10, min(10, output)); % Saturate between -10 and 10
        
    catch ME
        warning('Neural network prediction failed: %s', ME.message);
        % Fallback to simple PID control
        persistent integral_term prev_error
        if isempty(prev_error)
            prev_error = 0;
            integral_term = 0;
        end
        
        % Simple PID fallback
        Kp = 5; Ki = 1; Kd = 0.5;
        dt = 0.02; % Updated to match fast training sample time
        
        integral_term = integral_term + error * dt;
        derivative_term = (error - prev_error) / dt;
        output = Kp*error + Ki*integral_term + Kd*derivative_term;
        
        prev_error = error;
        output = max(-10, min(10, output));
    end
end 
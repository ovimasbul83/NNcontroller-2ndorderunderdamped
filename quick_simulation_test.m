function quick_simulation_test(sys_ss, net, params)
% QUICK_SIMULATION_TEST - Run a quick test of the NN controller
% Provides immediate feedback on controller performance
%
% Inputs:
%   sys_ss - Plant state-space model
%   net - Trained neural network controller
%   params - Training parameters

    fprintf('Running quick simulation test...\n');
    
    % Simulation parameters
    dt = params.dt;
    t_sim = 25; % 25 second simulation
    t = 0:dt:t_sim;
    n_steps = length(t);
    
    % Create test reference signal (step + sine)
    reference = zeros(1, n_steps);
    reference(t >= 3) = 1.0;                    % Step at t=3s
    reference = reference + 0.3*sin(0.5*pi*t);  % Add sinusoidal component
    
    % Initialize simulation variables
    y = zeros(1, n_steps);           % Plant output
    u = zeros(1, n_steps);           % Control signal
    x = zeros(size(sys_ss.A, 1), 1); % Plant states
    
    % Neural network sequence buffer
    sequence_length = params.sequence_length;
    sequence_buffer = zeros(3, sequence_length); % [error, output, control]
    
    % Add some process noise for realism
    noise_std = 0.01;
    process_noise = noise_std * randn(1, n_steps);
    
    fprintf('Simulating closed-loop system...\n');
    
    % Main simulation loop
    for k = 1:n_steps
        % Current error (with noise)
        error = reference(k) - (y(k) + process_noise(k));
        
        % Update sequence buffer (shift and add new data)
        if k > 1
            sequence_buffer(:, 1:end-1) = sequence_buffer(:, 2:end);
            sequence_buffer(1, end) = error;
            sequence_buffer(2, end) = y(k) + process_noise(k);
            sequence_buffer(3, end) = u(k-1);
        else
            % Initialize buffer for first step
            sequence_buffer(1, end) = error;
            sequence_buffer(2, end) = 0;
            sequence_buffer(3, end) = 0;
        end
        
        % Neural network control prediction
        try
            % Prepare input for network (features x sequence_length x batch_size)
            input_seq = reshape(sequence_buffer, [3, sequence_length, 1]);
            
            % Get control prediction
            prediction = predict(net, input_seq);
            
            % Extract current control signal (last time step)
            u(k) = prediction(1, end, 1);
            
            % Apply control limits
            u(k) = max(-10, min(10, u(k)));
            
        catch ME
            % Fallback to PID if NN fails
            persistent integral_error prev_error
            if isempty(prev_error)
                prev_error = 0;
                integral_error = 0;
            end
            
            % Simple PID fallback
            Kp = 5; Ki = 1; Kd = 0.5;
            integral_error = integral_error + error * dt;
            derivative_error = (error - prev_error) / dt;
            u(k) = Kp*error + Ki*integral_error + Kd*derivative_error;
            u(k) = max(-10, min(10, u(k)));
            prev_error = error;
            
            if k == 1
                warning('Neural network prediction failed, using PID fallback: %s', ME.message);
            end
        end
        
        % Plant simulation with time delay
        if k < n_steps
            % Apply input delay (0.1 seconds)
            delay_steps = round(0.1 / dt);
            if k > delay_steps
                u_delayed = u(k - delay_steps);
            else
                u_delayed = 0;
            end
            
            % Discrete-time plant update
            x_next = (eye(size(sys_ss.A)) + sys_ss.A*dt) * x + sys_ss.B * u_delayed * dt;
            y(k+1) = sys_ss.C * x_next + sys_ss.D * u_delayed;
            x = x_next;
        end
        
        % Progress indicator
        if mod(k, round(n_steps/10)) == 0
            fprintf('  Progress: %d%%\n', round(100*k/n_steps));
        end
    end
    
    % Calculate performance metrics
    error_signal = reference - y;
    iae = trapz(t, abs(error_signal));           % Integral Absolute Error
    ise = trapz(t, error_signal.^2);             % Integral Squared Error
    rmse = sqrt(mean(error_signal.^2));          % RMS Error
    max_error = max(abs(error_signal));          % Maximum Error
    
    % Control effort metrics
    control_effort = trapz(t, abs(u));           % Total control effort
    control_variation = sum(abs(diff(u)));       % Control signal variation
    
    fprintf('\nSimulation completed successfully!\n');
    fprintf('\nPerformance Metrics:\n');
    fprintf('  IAE (Integral Absolute Error): %.4f\n', iae);
    fprintf('  ISE (Integral Squared Error): %.4f\n', ise);
    fprintf('  RMSE: %.4f\n', rmse);
    fprintf('  Maximum Error: %.4f\n', max_error);
    fprintf('  Control Effort: %.4f\n', control_effort);
    fprintf('  Control Variation: %.4f\n', control_variation);
    
    % Create visualization
    create_simulation_plots(t, reference, y, u, error_signal, process_noise);
    
    % Performance assessment
    assess_performance(iae, rmse, max_error, control_effort);
end

function create_simulation_plots(t, reference, output, control, error, noise)
    % Create comprehensive simulation plots
    
    figure('Name', 'Quick Simulation Test Results', 'Position', [150, 150, 1200, 800]);
    
    % Plot 1: Reference tracking
    subplot(2, 3, 1);
    plot(t, reference, 'g-', 'LineWidth', 2.5);
    hold on;
    plot(t, output, 'b-', 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Signal');
    title('Reference Tracking');
    legend('Reference', 'Plant Output', 'Location', 'best');
    grid on;
    
    % Plot 2: Control signal
    subplot(2, 3, 2);
    plot(t, control, 'r-', 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Control Signal');
    title('Neural Network Control');
    grid on;
    ylim([-12, 12]); % Show saturation limits
    
    % Plot 3: Error signal
    subplot(2, 3, 3);
    plot(t, error, 'm-', 'LineWidth', 1.5);
    xlabel('Time (s)');
    ylabel('Error');
    title('Tracking Error');
    grid on;
    
    % Plot 4: Control signal histogram
    subplot(2, 3, 4);
    histogram(control, 30, 'Normalization', 'probability');
    xlabel('Control Signal');
    ylabel('Probability');
    title('Control Distribution');
    grid on;
    
    % Plot 5: Error histogram
    subplot(2, 3, 5);
    histogram(error, 30, 'Normalization', 'probability');
    xlabel('Error');
    ylabel('Probability');
    title('Error Distribution');
    grid on;
    
    % Plot 6: Phase plot (output vs control)
    subplot(2, 3, 6);
    plot(output, control, 'b.', 'MarkerSize', 4);
    xlabel('Plant Output');
    ylabel('Control Signal');
    title('Control vs Output Phase Plot');
    grid on;
    
    % Add overall title with key metrics
    rmse = sqrt(mean(error.^2));
    max_error = max(abs(error));
    sgtitle(sprintf('Quick Test Results - RMSE: %.4f, Max Error: %.4f', rmse, max_error), ...
            'FontSize', 14, 'FontWeight', 'bold');
end

function assess_performance(iae, rmse, max_error, control_effort)
    % Provide qualitative assessment of controller performance
    
    fprintf('\nPerformance Assessment:\n');
    
    % Define performance thresholds (adjust based on your requirements)
    excellent_iae = 5.0;
    good_iae = 10.0;
    excellent_rmse = 0.1;
    good_rmse = 0.2;
    excellent_max_error = 0.3;
    good_max_error = 0.5;
    
    % Overall score calculation
    score = 0;
    
    % IAE assessment
    if iae < excellent_iae
        fprintf('  ✓ Excellent steady-state performance (IAE = %.2f)\n', iae);
        score = score + 3;
    elseif iae < good_iae
        fprintf('  ✓ Good steady-state performance (IAE = %.2f)\n', iae);
        score = score + 2;
    else
        fprintf('  ⚠ Poor steady-state performance (IAE = %.2f)\n', iae);
        score = score + 1;
    end
    
    % RMSE assessment
    if rmse < excellent_rmse
        fprintf('  ✓ Excellent tracking accuracy (RMSE = %.3f)\n', rmse);
        score = score + 3;
    elseif rmse < good_rmse
        fprintf('  ✓ Good tracking accuracy (RMSE = %.3f)\n', rmse);
        score = score + 2;
    else
        fprintf('  ⚠ Poor tracking accuracy (RMSE = %.3f)\n', rmse);
        score = score + 1;
    end
    
    % Maximum error assessment
    if max_error < excellent_max_error
        fprintf('  ✓ Excellent transient response (Max Error = %.3f)\n', max_error);
        score = score + 3;
    elseif max_error < good_max_error
        fprintf('  ✓ Good transient response (Max Error = %.3f)\n', max_error);
        score = score + 2;
    else
        fprintf('  ⚠ Poor transient response (Max Error = %.3f)\n', max_error);
        score = score + 1;
    end
    
    % Control effort assessment
    if control_effort < 50
        fprintf('  ✓ Efficient control effort (Total = %.2f)\n', control_effort);
        score = score + 2;
    elseif control_effort < 100
        fprintf('  ✓ Reasonable control effort (Total = %.2f)\n', control_effort);
        score = score + 1;
    else
        fprintf('  ⚠ High control effort (Total = %.2f)\n', control_effort);
    end
    
    % Overall assessment
    max_score = 11;
    performance_percentage = (score / max_score) * 100;
    
    fprintf('\nOverall Performance: %.0f%% (%d/%d points)\n', performance_percentage, score, max_score);
    
    if performance_percentage >= 80
        fprintf('🎉 Excellent controller performance! Ready for deployment.\n');
    elseif performance_percentage >= 60
        fprintf('👍 Good controller performance. Consider fine-tuning for better results.\n');
    else
        fprintf('⚠️  Controller needs improvement. Consider:\n');
        fprintf('   - More training data\n');
        fprintf('   - Different network architecture\n');
        fprintf('   - Hyperparameter tuning\n');
        fprintf('   - Better data preprocessing\n');
    end
end 
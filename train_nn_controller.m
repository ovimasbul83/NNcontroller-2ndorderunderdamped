function [net, training_info] = train_nn_controller(training_data, validation_data, options)
% TRAIN_NN_CONTROLLER - Trains LSTM neural network controller
% 
% Inputs:
%   training_data - Training sequences structure
%   validation_data - Validation sequences structure  
%   options - Training options (optional)
%
% Returns:
%   net - Trained neural network
%   training_info - Training information and metrics

    if nargin < 3
        options = [];
    end
    
    % Set default training options
    default_options.max_epochs = 100;
    default_options.learning_rate = 0.001;
    default_options.mini_batch_size = 64;
    default_options.hidden_units = [50, 30];
    default_options.dropout = 0.2;
    default_options.validation_patience = 10;
    
    % Merge with user options
    if isempty(options)
        options = default_options;
    else
        fields = fieldnames(default_options);
        for i = 1:length(fields)
            if ~isfield(options, fields{i})
                options.(fields{i}) = default_options.(fields{i});
            end
        end
    end
    
    fprintf('Training Neural Network Controller...\n');
    fprintf('Hidden units: [%s]\n', num2str(options.hidden_units));
    fprintf('Max epochs: %d\n', options.max_epochs);
    fprintf('Learning rate: %.4f\n', options.learning_rate);
    
    % Prepare training data
    X_train_raw = training_data.input_sequences;
    Y_train_raw = training_data.target_sequences;
    X_val_raw = validation_data.input_sequences;
    Y_val_raw = validation_data.target_sequences;
    
    % Get dimensions
    [num_features, sequence_length, num_sequences] = size(X_train_raw);
    num_outputs = size(Y_train_raw, 1);
    
    fprintf('Input features: %d\n', num_features);
    fprintf('Sequence length: %d\n', sequence_length);
    fprintf('Training sequences: %d\n', num_sequences);
    fprintf('Validation sequences: %d\n', size(X_val_raw, 3));
    
    % Convert data to cell array format for LSTM training
    fprintf('Converting data to cell array format for LSTM...\n');
    X_train = cell(num_sequences, 1);
    Y_train = cell(num_sequences, 1);
    
    for i = 1:num_sequences
        % Extract sequence and transpose for LSTM format [features x timesteps]
        X_train{i} = squeeze(X_train_raw(:, :, i)); % [3 x 50]
        Y_train{i} = squeeze(Y_train_raw(:, :, i)); % [1 x 50]
    end
    
    % Convert validation data
    num_val = size(X_val_raw, 3);
    X_val = cell(num_val, 1);
    Y_val = cell(num_val, 1);
    
    for i = 1:num_val
        X_val{i} = squeeze(X_val_raw(:, :, i));
        Y_val{i} = squeeze(Y_val_raw(:, :, i));
    end
    
    fprintf('Data conversion completed.\n');
    
    % Define network architecture
    layers = [
        sequenceInputLayer(num_features, 'Name', 'input')
        
        lstmLayer(options.hidden_units(1), 'OutputMode', 'sequence', 'Name', 'lstm1')
        dropoutLayer(options.dropout, 'Name', 'dropout1')
        
        lstmLayer(options.hidden_units(2), 'OutputMode', 'sequence', 'Name', 'lstm2') 
        dropoutLayer(options.dropout, 'Name', 'dropout2')
        
        fullyConnectedLayer(num_outputs, 'Name', 'fc')
        regressionLayer('Name', 'output')
    ];
    
    % Training options
    training_options = trainingOptions('adam', ...
        'MaxEpochs', options.max_epochs, ...
        'MiniBatchSize', options.mini_batch_size, ...
        'InitialLearnRate', options.learning_rate, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.5, ...
        'LearnRateDropPeriod', 20, ...
        'ValidationData', {X_val, Y_val}, ...
        'ValidationFrequency', 50, ...
        'ValidationPatience', options.validation_patience, ...
        'Plots', 'training-progress', ...
        'Verbose', true, ...
        'Shuffle', 'every-epoch', ...
        'ExecutionEnvironment', 'auto');
    
    % Train the network
    fprintf('Starting network training...\n');
    tic;
    [net, training_info] = trainNetwork(X_train, Y_train, layers, training_options);
    training_time = toc;
    
    fprintf('Training completed in %.2f seconds\n', training_time);
    
    % Evaluate performance on validation data
    fprintf('Evaluating on validation data...\n');
    Y_pred = predict(net, X_val);
    
    % Convert predictions back to array format for evaluation
    if iscell(Y_pred)
        Y_val_array = zeros(1, sequence_length, num_val);
        Y_pred_array = zeros(1, sequence_length, num_val);
        
        for i = 1:num_val
            Y_val_array(1, :, i) = Y_val{i};
            Y_pred_array(1, :, i) = Y_pred{i};
        end
    else
        Y_val_array = Y_val_raw;
        Y_pred_array = Y_pred;
    end
    
    val_mse = mean((Y_val_array(:) - Y_pred_array(:)).^2);
    val_rmse = sqrt(val_mse);
    
    fprintf('Validation RMSE: %.4f\n', val_rmse);
    
    % Save trained network
    save('trained_nn_controller.mat', 'net', 'training_info', 'options');
    fprintf('Trained network saved to trained_nn_controller.mat\n');
    
    % Plot training results
    plot_training_results(training_info, Y_val_array, Y_pred_array);
    
    % Test on a sample sequence
    test_controller_sample(net, validation_data);
end

function plot_training_results(training_info, Y_true, Y_pred)
    % Plot training and validation loss
    figure('Name', 'Training Results', 'Position', [100, 100, 1200, 400]);
    
    subplot(1, 3, 1);
    plot(training_info.TrainingLoss, 'b-', 'LineWidth', 1.5);
    hold on;
    if ~isempty(training_info.ValidationLoss)
        plot(training_info.ValidationLoss, 'r-', 'LineWidth', 1.5);
        legend('Training', 'Validation');
    else
        legend('Training');
    end
    xlabel('Iteration');
    ylabel('Loss');
    title('Training Progress');
    grid on;
    
    % Plot prediction vs actual for validation data
    subplot(1, 3, 2);
    sample_seq = 1;
    seq_len = size(Y_true, 2);
    time_steps = 1:seq_len;
    
    plot(time_steps, squeeze(Y_true(1, :, sample_seq)), 'b-', 'LineWidth', 2);
    hold on;
    plot(time_steps, squeeze(Y_pred(1, :, sample_seq)), 'r--', 'LineWidth', 2);
    xlabel('Time Step');
    ylabel('Control Signal');
    title('Sample Prediction');
    legend('Actual', 'Predicted');
    grid on;
    
    % Scatter plot of all predictions
    subplot(1, 3, 3);
    scatter(Y_true(:), Y_pred(:), 20, 'filled');
    hold on;
    min_val = min([Y_true(:); Y_pred(:)]);
    max_val = max([Y_true(:); Y_pred(:)]);
    plot([min_val, max_val], [min_val, max_val], 'r-', 'LineWidth', 2);
    xlabel('Actual Control');
    ylabel('Predicted Control');
    title('Prediction Accuracy');
    axis equal;
    grid on;
    
    % Calculate and display R-squared
    ss_res = sum((Y_true(:) - Y_pred(:)).^2);
    ss_tot = sum((Y_true(:) - mean(Y_true(:))).^2);
    r_squared = 1 - (ss_res / ss_tot);
    text(0.1, 0.9, sprintf('R² = %.4f', r_squared), 'Units', 'normalized', ...
         'FontSize', 12, 'BackgroundColor', 'white');
end

function test_controller_sample(net, validation_data)
    % Test the controller on a sample validation sequence
    
    figure('Name', 'Controller Test Sample', 'Position', [200, 200, 800, 600]);
    
    % Select a random validation sequence
    n_val = size(validation_data.input_sequences, 3);
    test_idx = randi(n_val);
    
    X_test = squeeze(validation_data.input_sequences(:, :, test_idx));
    Y_test = squeeze(validation_data.target_sequences(:, :, test_idx));
    ref_test = squeeze(validation_data.reference_sequences(:, :, test_idx));
    
    % Predict using the network
    Y_pred = predict(net, X_test);
    
    % Handle cell array output
    if iscell(Y_pred)
        Y_pred = Y_pred{1};
    end
    
    time_steps = 1:size(X_test, 2);
    
    % Plot results
    subplot(3, 1, 1);
    plot(time_steps, ref_test, 'g-', 'LineWidth', 2);
    hold on;
    plot(time_steps, X_test(2, :), 'b-', 'LineWidth', 1.5);
    ylabel('Signal');
    title('Reference vs Output');
    legend('Reference', 'Plant Output');
    grid on;
    
    subplot(3, 1, 2);
    plot(time_steps, X_test(1, :), 'r-', 'LineWidth', 1.5);
    ylabel('Error');
    title('Control Error');
    grid on;
    
    subplot(3, 1, 3);
    plot(time_steps, Y_test, 'b-', 'LineWidth', 2);
    hold on;
    plot(time_steps, Y_pred, 'r--', 'LineWidth', 2);
    xlabel('Time Step');
    ylabel('Control Signal');
    title('Control Signal Comparison');
    legend('Actual', 'NN Predicted');
    grid on;
    
    % Calculate performance metrics
    mse = mean((Y_test(:) - Y_pred(:)).^2);
    rmse = sqrt(mse);
    mae = mean(abs(Y_test(:) - Y_pred(:)));
    
    fprintf('\nSample Test Performance:\n');
    fprintf('MSE: %.6f\n', mse);
    fprintf('RMSE: %.6f\n', rmse);
    fprintf('MAE: %.6f\n', mae);
end 
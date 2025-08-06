%% MAIN_TRAINING_SCRIPT - Complete Neural Network Controller Training
% This script demonstrates the complete workflow for creating and training
% a time series neural network controller for a plant system
%
% Workflow:
% 1. Define plant model
% 2. Generate training data with various reference signals
% 3. Train LSTM neural network controller
% 4. Create Simulink model for testing
% 5. Validate performance

clear; clc; close all;

fprintf('=== Neural Network Controller Training Workflow ===\n\n');

%% Step 1: Define Plant Model
fprintf('Step 1: Defining plant model...\n');
[sys_tf, sys_ss, plant_params] = plant_model();

%% Step 2: Generate Training Data
fprintf('\nStep 2: Generating training data...\n');

% Training parameters
training_params.total_time = 20;         
training_params.dt = 0.02;              
training_params.sequence_length = 30;    
training_params.n_sequences = 1000;     
training_params.val_ratio = 0.2;        

% Generate training and validation data
[training_data, validation_data] = generate_training_data(sys_ss, training_params);

%% Step 3: Train Neural Network Controller
fprintf('\nStep 3: Training neural network controller...\n');

% Training options
nn_options.max_epochs = 8;             
nn_options.learning_rate = 0.003;      
nn_options.mini_batch_size = 128;      
nn_options.hidden_units = [30, 20];    
nn_options.dropout = 0.1;              
nn_options.validation_patience = 3;    

% Train the network
[trained_net, training_info] = train_nn_controller(training_data, validation_data, nn_options);

%% Step 4: Create Simulink Model
fprintf('\nStep 4: Creating Simulink model...\n');
create_simulink_model();

%% Step 5: Test Controller Performance
fprintf('\nStep 5: Testing controller performance...\n');

% Simple validation metrics
X_val = validation_data.input_sequences;
Y_val = validation_data.target_sequences;

% Test single sample
test_sample = squeeze(X_val(:, :, 1));
actual_sample = squeeze(Y_val(:, :, 1));
pred_sample = predict(trained_net, test_sample);

if iscell(pred_sample)
    pred_sample = pred_sample{1};
end

quick_rmse = sqrt(mean((actual_sample(:) - pred_sample(:)).^2));
quick_mae = mean(abs(actual_sample(:) - pred_sample(:)));

fprintf('Validation RMSE: %.4f\n', quick_rmse);
fprintf('Validation MAE: %.4f\n', quick_mae);

%% Step 6: Summary
fprintf('\n=== Training Summary ===\n');
fprintf('Training sequences: %d\n', size(training_data.input_sequences, 3));
fprintf('Validation sequences: %d\n', size(validation_data.input_sequences, 3));
fprintf('Training epochs: %d\n', length(training_info.TrainingLoss));
fprintf('Final training loss: %.6f\n', training_info.TrainingLoss(end));

fprintf('\nFiles created:\n');
fprintf('  - trained_nn_controller.mat\n');
fprintf('  - training_data.mat\n');
fprintf('  - nn_controller_plant_model.slx\n');

%% Optional: Run quick simulation test
fprintf('\nRunning quick simulation test...\n');
quick_simulation_test(sys_ss, trained_net, training_params);

fprintf('\n=== Training Complete ===\n'); 
function create_simulink_model()
% CREATE_SIMULINK_MODEL - Creates a Simulink model with NN controller and plant
% This function automatically builds a complete simulation model

    model_name = 'nn_controller_plant_model';
    
    % Create new model
    new_system(model_name);
    open_system(model_name);
    
    fprintf('Creating Simulink model: %s\n', model_name);
    
    % Set model parameters
    set_param(model_name, 'SolverType', 'Variable-step');
    set_param(model_name, 'Solver', 'ode45');
    set_param(model_name, 'StartTime', '0');
    set_param(model_name, 'StopTime', '50');
    set_param(model_name, 'RelTol', '1e-6');
    
    % Block positions
    ref_pos = [50, 100, 80, 130];
    sum_pos = [120, 95, 140, 135];
    controller_pos = [180, 80, 280, 150];
    delay_pos = [320, 95, 360, 125];
    plant_pos = [400, 80, 500, 150];
    scope1_pos = [540, 50, 590, 100];
    scope2_pos = [540, 120, 590, 170];
    scope3_pos = [320, 160, 370, 190];
    unit_delay_pos = [250, 200, 290, 230];
    
    % Add reference signal
    add_block('simulink/Sources/Step', [model_name '/Reference']);
    set_param([model_name '/Reference'], 'Position', ref_pos);
    set_param([model_name '/Reference'], 'Time', '5');
    set_param([model_name '/Reference'], 'After', '1');
    
    % Add sum block for error calculation
    add_block('simulink/Math Operations/Sum', [model_name '/Error_Sum']);
    set_param([model_name '/Error_Sum'], 'Position', sum_pos);
    set_param([model_name '/Error_Sum'], 'Inputs', '+-');
    
    % Add neural network controller
    add_block('simulink/User-Defined Functions/MATLAB Function', [model_name '/NN_Controller']);
    set_param([model_name '/NN_Controller'], 'Position', controller_pos);
    
    % Set the MATLAB function code for the controller
    controller_code = sprintf([...
        'function control_signal = fcn(reference, plant_output, control_prev)\n' ...
        '%%#codegen\n' ...
        'coder.extrinsic(''nn_controller_simulink'');\n' ...
        'control_signal = 0;\n' ...
        'control_signal = nn_controller_simulink(reference, plant_output, control_prev);\n'
    ]);
    
    % Get the Stateflow chart associated with the MATLAB Function block
    chart = find(slroot, '-isa', 'Stateflow.EMChart', 'Path', [model_name '/NN_Controller']);
    if ~isempty(chart)
        chart.Script = controller_code;
    end
    
    % Add unit delay for previous control signal
    add_block('simulink/Discrete/Unit Delay', [model_name '/Control_Delay']);
    set_param([model_name '/Control_Delay'], 'Position', unit_delay_pos);
    set_param([model_name '/Control_Delay'], 'InitialCondition', '0');
    
    % Add transport delay for plant input delay
    add_block('simulink/Continuous/Transport Delay', [model_name '/Input_Delay']);
    set_param([model_name '/Input_Delay'], 'Position', delay_pos);
    set_param([model_name '/Input_Delay'], 'DelayTime', '0.1');
    
    % Add plant transfer function
    add_block('simulink/Continuous/Transfer Fcn', [model_name '/Plant']);
    set_param([model_name '/Plant'], 'Position', plant_pos);
    
    % Get plant parameters
    [~, ~, plant_params] = plant_model();
    num = plant_params.K * plant_params.wn^2;
    den = [1, 2*plant_params.zeta*plant_params.wn, plant_params.wn^2];
    
    set_param([model_name '/Plant'], 'Numerator', mat2str(num));
    set_param([model_name '/Plant'], 'Denominator', mat2str(den));
    
    % Add scopes for visualization
    add_block('simulink/Sinks/Scope', [model_name '/Reference_Output_Scope']);
    set_param([model_name '/Reference_Output_Scope'], 'Position', scope1_pos);
    set_param([model_name '/Reference_Output_Scope'], 'NumInputPorts', '2');
    
    add_block('simulink/Sinks/Scope', [model_name '/Error_Scope']);
    set_param([model_name '/Error_Scope'], 'Position', scope2_pos);
    
    add_block('simulink/Sinks/Scope', [model_name '/Control_Scope']);
    set_param([model_name '/Control_Scope'], 'Position', scope3_pos);
    
    % Connect blocks
    try
        % Reference to sum and scope
        add_line(model_name, 'Reference/1', 'Error_Sum/1');
        add_line(model_name, 'Reference/1', 'Reference_Output_Scope/1');
        
        % Sum output (error) to controller and error scope
        add_line(model_name, 'Error_Sum/1', 'Error_Scope/1');
        
        % Controller connections
        add_line(model_name, 'Reference/1', 'NN_Controller/1');
        add_line(model_name, 'Plant/1', 'NN_Controller/2');
        add_line(model_name, 'Control_Delay/1', 'NN_Controller/3');
        
        % Controller output to delay and plant
        add_line(model_name, 'NN_Controller/1', 'Input_Delay/1');
        add_line(model_name, 'NN_Controller/1', 'Control_Delay/1');
        add_line(model_name, 'NN_Controller/1', 'Control_Scope/1');
        
        % Delayed control to plant
        add_line(model_name, 'Input_Delay/1', 'Plant/1');
        
        % Plant output to sum (feedback) and scope
        add_line(model_name, 'Plant/1', 'Error_Sum/2');
        add_line(model_name, 'Plant/1', 'Reference_Output_Scope/2');
        
        fprintf('All connections made successfully\n');
        
    catch ME
        warning('Error connecting blocks: %s', ME.message);
    end
    
    % Configure scopes
    try
        % Configure reference/output scope
        ref_out_scope = [model_name '/Reference_Output_Scope'];
        scopeConfig.NumInputPorts = '2';
        scopeConfig.LayoutDimensions = [2,1];
        
        % Configure error scope  
        error_scope = [model_name '/Error_Scope'];
        
        % Configure control scope
        control_scope = [model_name '/Control_Scope'];
        
    catch ME
        warning('Error configuring scopes: %s', ME.message);
    end
    
    % Save the model
    save_system(model_name);
    
    fprintf('Simulink model created successfully: %s.slx\n', model_name);
    fprintf('Model includes:\n');
    fprintf('- Reference signal generator\n');
    fprintf('- Neural network controller\n');
    fprintf('- Plant with time delay\n');
    fprintf('- Visualization scopes\n');
    fprintf('\nTo run simulation:\n');
    fprintf('1. Ensure neural network is trained (run main_training_script.m)\n');
    fprintf('2. Click Run in Simulink\n');
    fprintf('3. View results in scopes\n');
end 
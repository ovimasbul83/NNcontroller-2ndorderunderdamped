function [sys_tf, sys_ss, plant_params] = plant_model()
% PLANT_MODEL - Defines the plant to be controlled
% This function creates a second-order underdamped system commonly found
% in mechanical and electrical systems
%
% Returns:
%   sys_tf - Transfer function representation
%   sys_ss - State-space representation  
%   plant_params - Structure with plant parameters

    % Plant parameters (second-order underdamped system)
    plant_params.wn = 2.0;        % Natural frequency (rad/s)
    plant_params.zeta = 0.3;      % Damping ratio (underdamped)
    plant_params.K = 1.5;         % DC gain
    plant_params.delay = 0.1;     % Time delay (seconds)
    
    % Transfer function: K*wn^2 / (s^2 + 2*zeta*wn*s + wn^2) * e^(-delay*s)
    num = plant_params.K * plant_params.wn^2;
    den = [1, 2*plant_params.zeta*plant_params.wn, plant_params.wn^2];
    
    % Create transfer function
    sys_tf = tf(num, den);
    
    % Add time delay
    sys_tf.InputDelay = plant_params.delay;
    
    % Convert to state-space for simulation
    sys_ss = ss(sys_tf);
    
    % Display plant information
    fprintf('Plant Model Created:\n');
    fprintf('Natural Frequency: %.2f rad/s\n', plant_params.wn);
    fprintf('Damping Ratio: %.2f\n', plant_params.zeta);
    fprintf('DC Gain: %.2f\n', plant_params.K);
    fprintf('Time Delay: %.2f s\n', plant_params.delay);
    fprintf('Transfer Function:\n');
    disp(sys_tf);
    
    % Plot step response
    figure('Name', 'Plant Step Response');
    step(sys_tf);
    grid on;
    title('Plant Step Response');
end 
# Neural Network Time Series Controller for Plant Systems

This MATLAB/Simulink project implements a time series neural network controller using Long Short-Term Memory (LSTM) networks to control a plant system. The controller learns from training data generated with classical control methods and can handle various reference signals.

## 📋 Project Overview

The project demonstrates a complete workflow for developing, training, and testing a neural network controller:

1. **Plant Model**: Second-order underdamped system with time delay
2. **Data Generation**: Multiple reference signal types (step, ramp, sine, chirp, random)
3. **Neural Network**: LSTM-based controller with sequence learning
4. **Training**: Comprehensive training with validation
5. **Testing**: Simulink integration and performance validation

## 🏗️ Project Structure

```
├── main_training_script.m          # Main script - run this first
├── plant_model.m                   # Plant definition and parameters
├── generate_training_data.m        # Training data generation
├── train_nn_controller.m           # Neural network training
├── nn_controller_simulink.m        # Simulink integration function
├── create_simulink_model.m         # Automatic Simulink model creation
├── validate_controller_performance.m # Performance validation
├── quick_simulation_test.m         # Quick performance test
└── README.md                       # This file
```

## 🚀 Quick Start

### Prerequisites

- MATLAB R2020a or later
- Deep Learning Toolbox
- Simulink
- Control System Toolbox (recommended)

### Installation & Running

1. **Clone or download** all files to your MATLAB workspace
2. **Run the main script**:
   ```matlab
   main_training_script
   ```
3. **Wait for training** to complete (typically 5-15 minutes)
4. **Open the Simulink model**:
   ```matlab
   open_system('nn_controller_plant_model.slx')
   ```
5. **Run the simulation** in Simulink

## 📊 Components Description

### Plant Model (`plant_model.m`)
- **Type**: Second-order underdamped system
- **Parameters**: 
  - Natural frequency: 2.0 rad/s
  - Damping ratio: 0.3
  - DC gain: 1.5
  - Time delay: 0.1 s
- **Transfer Function**: `1.5 * 4 / (s² + 1.2s + 4) * e^(-0.1s)`

### Training Data Generation (`generate_training_data.m`)
Creates diverse training scenarios with:
- **Step responses** (various amplitudes and timings)
- **Ramp signals** (different slopes)
- **Sinusoidal signals** (various frequencies and amplitudes)
- **Chirp signals** (frequency sweeps)
- **Filtered random signals**
- **Multi-step sequences**

Each scenario is simulated with a PID controller to generate optimal control trajectories.

### Neural Network Architecture
- **Type**: LSTM (Long Short-Term Memory)
- **Layers**: 
  - Input: 3 features (error, output, previous control)
  - LSTM Layer 1: 50 units
  - LSTM Layer 2: 30 units
  - Fully Connected: 1 output (control signal)
- **Sequence Length**: 50 time steps
- **Training**: Adam optimizer with learning rate scheduling

### Performance Metrics
The system evaluates performance using:
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **IAE**: Integral Absolute Error
- **ISE**: Integral Squared Error
- **R²**: Coefficient of determination
- **Settling time**: For step responses
- **Overshoot**: Peak overshoot percentage

## 🎛️ Customization

### Modifying Plant Parameters
Edit `plant_model.m` to change:
```matlab
plant_params.wn = 2.0;        % Natural frequency
plant_params.zeta = 0.3;      % Damping ratio
plant_params.K = 1.5;         % DC gain
plant_params.delay = 0.1;     % Time delay
```

### Adjusting Training Parameters
In `main_training_script.m`, modify:
```matlab
training_params.total_time = 100;        % Simulation time
training_params.sequence_length = 50;    % LSTM sequence length
training_params.n_sequences = 1000;     % Number of sequences

nn_options.max_epochs = 50;              % Training epochs
nn_options.hidden_units = [50, 30];     % LSTM architecture
nn_options.learning_rate = 0.001;       % Learning rate
```

### Adding New Reference Signals
In `generate_training_data.m`, add new signal types to the `generate_signal_type` function.

## 📈 Results and Visualization

The training process generates several plots:
1. **Training Progress**: Loss curves for training and validation
2. **Prediction Accuracy**: Scatter plot of predicted vs actual
3. **Sample Sequences**: Time series comparisons
4. **Closed-Loop Performance**: Step, ramp, and sine responses
5. **Error Analysis**: Distribution and statistics

## 🔧 Troubleshooting

### Common Issues

**"Neural network prediction failed"**
- Ensure `trained_nn_controller.mat` exists
- Check if Deep Learning Toolbox is installed
- Verify MATLAB version compatibility

**Poor controller performance**
- Increase training data (`training_params.n_sequences`)
- Extend training epochs (`nn_options.max_epochs`)
- Adjust network architecture (`nn_options.hidden_units`)
- Improve data diversity in `generate_training_data.m`

**Simulink model errors**
- Ensure all MATLAB functions are in the path
- Check that the neural network file exists
- Verify Simulink version compatibility

### Performance Optimization

1. **More Training Data**: Increase `n_sequences` for better generalization
2. **Longer Sequences**: Increase `sequence_length` for better memory
3. **Network Depth**: Add more LSTM layers or units
4. **Data Augmentation**: Add more signal types and noise
5. **Hyperparameter Tuning**: Experiment with learning rates and batch sizes

## 📚 Technical Details

### Input Features
The neural network receives three time series inputs:
1. **Error**: `reference - plant_output`
2. **Plant Output**: Current system response
3. **Previous Control**: Last control signal (for stability)

### Training Strategy
1. **Classical Control**: Generate optimal trajectories using PID
2. **Sequence Learning**: Train LSTM to predict control sequences
3. **Online Adaptation**: Use sliding window for real-time prediction
4. **Validation**: Test on unseen signal types and scenarios

### Real-Time Implementation
The Simulink integration:
- Maintains a rolling buffer of recent measurements
- Predicts control signals using the trained LSTM
- Applies control limits and safety constraints
- Falls back to PID control if neural network fails

## 🎯 Applications

This controller framework is suitable for:
- **Mechanical Systems**: Position/velocity control
- **Process Control**: Temperature, pressure, flow control
- **Robotics**: Joint control, trajectory following
- **Aerospace**: Attitude control, guidance systems
- **Automotive**: Engine control, suspension systems

## 📖 References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural computation.
2. Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT press.
3. Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction.

## 🤝 Contributing

Feel free to extend this project by:
- Adding new plant models
- Implementing different neural network architectures
- Creating more sophisticated training data
- Developing advanced validation metrics
- Optimizing real-time performance

## 📄 License

This project is provided for educational and research purposes. Feel free to use and modify according to your needs.

---

**Happy Controlling! 🎮**

For questions or issues, please check the troubleshooting section or review the code comments for detailed explanations. 
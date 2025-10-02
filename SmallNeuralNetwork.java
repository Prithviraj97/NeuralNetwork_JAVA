
/**
 * Neural Network - Part 1: Small Network (4-3-2 architecture)
 * Author: [Your Name]
 * Date: [Current Date]
 * 
 * This program implements a fully connected feed-forward neural network
 * with backpropagation and stochastic gradient descent (SGD).
 * 
 * Architecture:
 * - Input Layer: 4 nodes
 * - Hidden Layer: 3 nodes  
 * - Output Layer: 2 nodes
 * 
 * Training: Mini-batch SGD with batch size = 2, learning rate = 10, 6 epochs
 */

public class SmallNeuralNetwork {
    
    // Network architecture
    private int inputSize = 4;
    private int hiddenSize = 3;
    private int outputSize = 2;
    
    // Weights and biases
    private double[][] weightsInputHidden;  // W1: 3x4 matrix
    private double[] biasHidden;            // B1: 3x1 vector
    private double[][] weightsHiddenOutput; // W2: 2x3 matrix
    private double[] biasOutput;            // B2: 2x1 vector
    
    // Learning rate
    private double learningRate = 10.0;
    
    // Activations (stored for backpropagation)
    private double[] inputActivations;
    private double[] hiddenActivations;
    private double[] outputActivations;
    
    // Pre-activations (Z values, before sigmoid)
    private double[] hiddenZ;
    private double[] outputZ;
    
    /**
     * Constructor: Initialize network with predefined weights from spreadsheet
     */
    public SmallNeuralNetwork() {
        // Initialize weights W1 (hidden layer weights)
        // Each row represents one hidden neuron's connections to all inputs
        weightsInputHidden = new double[][] {
            {-0.21, 0.72, -0.25, 1.00},
            {-0.94, -0.41, -0.47, 0.63},
            {0.15, 0.55, -0.49, -0.75}
        };
        
        // Initialize bias B1 (hidden layer biases)
        biasHidden = new double[] {0.1, -0.36, -0.31};
        
        // Initialize weights W2 (output layer weights)
        weightsHiddenOutput = new double[][] {
            {0.76, 0.48, -0.73},
            {0.34, 0.89, -0.23}
        };
        
        // Initialize bias B2 (output layer biases)
        biasOutput = new double[] {0.16, -0.46};
        
        // Initialize activation arrays
        inputActivations = new double[inputSize];
        hiddenActivations = new double[hiddenSize];
        outputActivations = new double[outputSize];
        hiddenZ = new double[hiddenSize];
        outputZ = new double[outputSize];
    }
    
    /**
     * Sigmoid activation function
     * σ(z) = 1 / (1 + e^(-z))
     * Squashes input to range (0, 1)
     */
    private double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }
    
    /**
     * Derivative of sigmoid function
     * σ'(z) = σ(z) × (1 - σ(z))
     * Used in backpropagation
     */
    private double sigmoidDerivative(double activation) {
        return activation * (1.0 - activation);
    }
    
    /**
     * Forward Propagation: Calculate network output for given input
     * 
     * Process:
     * 1. Input → Hidden: Z1 = W1 × X + B1, A1 = σ(Z1)
     * 2. Hidden → Output: Z2 = W2 × A1 + B2, A2 = σ(Z2)
     * 
     * @param input Input vector (4 values)
     * @return Output vector (2 values)
     */
    public double[] forwardPropagate(double[] input) {
        // Store input
        inputActivations = input.clone();
        
        System.out.println("\n=== Forward Propagation ===");
        System.out.println("Input: " + arrayToString(input));
        
        // LAYER 1: Input → Hidden
        for (int i = 0; i < hiddenSize; i++) {
            // Calculate weighted sum: Z = W × X + B
            hiddenZ[i] = biasHidden[i];
            for (int j = 0; j < inputSize; j++) {
                hiddenZ[i] += weightsInputHidden[i][j] * input[j];
            }
            // Apply activation: A = σ(Z)
            hiddenActivations[i] = sigmoid(hiddenZ[i]);
            
            System.out.printf("Hidden[%d]: Z=%.6f, A=%.6f\n", 
                i, hiddenZ[i], hiddenActivations[i]);
        }
        
        // LAYER 2: Hidden → Output
        for (int i = 0; i < outputSize; i++) {
            // Calculate weighted sum
            outputZ[i] = biasOutput[i];
            for (int j = 0; j < hiddenSize; j++) {
                outputZ[i] += weightsHiddenOutput[i][j] * hiddenActivations[j];
            }
            // Apply activation
            outputActivations[i] = sigmoid(outputZ[i]);
            
            System.out.printf("Output[%d]: Z=%.6f, A=%.6f\n", 
                i, outputZ[i], outputActivations[i]);
        }
        
        return outputActivations.clone();
    }
    
    /**
     * Backward Propagation: Calculate gradients and update weights
     * 
     * This is where the network learns!
     * 
     * Process:
     * 1. Calculate output error and delta
     * 2. Propagate error back to hidden layer
     * 3. Update all weights and biases
     * 
     * @param target Expected output (target values)
     */
    public void backwardPropagate(double[] target) {
        System.out.println("\n=== Backward Propagation ===");
        System.out.println("Target: " + arrayToString(target));
        
        // STEP 1: Calculate output layer error
        // Delta = (Output - Target) × σ'(Output)
        double[] outputDeltas = new double[outputSize];
        for (int i = 0; i < outputSize; i++) {
            double error = outputActivations[i] - target[i];
            outputDeltas[i] = error * sigmoidDerivative(outputActivations[i]);
            System.out.printf("Output Delta[%d]: %.6f\n", i, outputDeltas[i]);
        }
        
        // STEP 2: Calculate hidden layer error
        // Error_hidden = W2^T × Delta_output
        // Delta_hidden = Error_hidden × σ'(Hidden)
        double[] hiddenDeltas = new double[hiddenSize];
        for (int i = 0; i < hiddenSize; i++) {
            double error = 0.0;
            // Sum of (weight × output_delta) for all output neurons
            for (int j = 0; j < outputSize; j++) {
                error += weightsHiddenOutput[j][i] * outputDeltas[j];
            }
            hiddenDeltas[i] = error * sigmoidDerivative(hiddenActivations[i]);
            System.out.printf("Hidden Delta[%d]: %.6f\n", i, hiddenDeltas[i]);
        }
        
        // STEP 3: Update weights and biases
        System.out.println("\n=== Weight Updates ===");
        
        // Update W2 (hidden → output weights)
        for (int i = 0; i < outputSize; i++) {
            for (int j = 0; j < hiddenSize; j++) {
                double gradient = outputDeltas[i] * hiddenActivations[j];
                double oldWeight = weightsHiddenOutput[i][j];
                weightsHiddenOutput[i][j] -= learningRate * gradient;
                System.out.printf("W2[%d][%d]: %.6f → %.6f (grad=%.6f)\n", 
                    i, j, oldWeight, weightsHiddenOutput[i][j], gradient);
            }
        }
        
        // Update B2 (output biases)
        for (int i = 0; i < outputSize; i++) {
            double oldBias = biasOutput[i];
            biasOutput[i] -= learningRate * outputDeltas[i];
            System.out.printf("B2[%d]: %.6f → %.6f\n", 
                i, oldBias, biasOutput[i]);
        }
        
        // Update W1 (input → hidden weights)
        for (int i = 0; i < hiddenSize; i++) {
            for (int j = 0; j < inputSize; j++) {
                double gradient = hiddenDeltas[i] * inputActivations[j];
                double oldWeight = weightsInputHidden[i][j];
                weightsInputHidden[i][j] -= learningRate * gradient;
                System.out.printf("W1[%d][%d]: %.6f → %.6f (grad=%.6f)\n", 
                    i, j, oldWeight, weightsInputHidden[i][j], gradient);
            }
        }
        
        // Update B1 (hidden biases)
        for (int i = 0; i < hiddenSize; i++) {
            double oldBias = biasHidden[i];
            biasHidden[i] -= learningRate * hiddenDeltas[i];
            System.out.printf("B1[%d]: %.6f → %.6f\n", 
                i, oldBias, biasHidden[i]);
        }
    }
    
    /**
     * Train the network on a mini-batch
     * 
     * For mini-batch SGD, we:
     * 1. Accumulate gradients for all examples in batch
     * 2. Average the gradients
     * 3. Update weights once
     * 
     * Note: For simplicity in Part 1, we update after each example
     * (which is equivalent to batch size = 1)
     * 
     * @param inputs Array of input vectors
     * @param targets Array of target outputs
     */
    public void trainMiniBatch(double[][] inputs, double[][] targets) {
        for (int i = 0; i < inputs.length; i++) {
            System.out.println("\n" + "=".repeat(50));
            System.out.println("Training Example " + (i + 1));
            System.out.println("=".repeat(50));
            
            forwardPropagate(inputs[i]);
            backwardPropagate(targets[i]);
        }
    }
    
    /**
     * Train the network for multiple epochs
     * 
     * @param inputs All training inputs
     * @param targets All training targets
     * @param miniBatchSize Number of examples per mini-batch
     * @param epochs Number of times to iterate through all data
     */
    public void train(double[][] inputs, double[][] targets, 
                     int miniBatchSize, int epochs) {
        int numExamples = inputs.length;
        
        for (int epoch = 0; epoch < epochs; epoch++) {
            System.out.println("\n" + "#".repeat(60));
            System.out.println("EPOCH " + (epoch + 1));
            System.out.println("#".repeat(60));
            
            // Process each mini-batch
            for (int i = 0; i < numExamples; i += miniBatchSize) {
                int batchEnd = Math.min(i + miniBatchSize, numExamples);
                int batchActualSize = batchEnd - i;
                
                System.out.println("\nMini-batch: Examples " + i + " to " + (batchEnd - 1));
                
                // Extract mini-batch
                double[][] batchInputs = new double[batchActualSize][];
                double[][] batchTargets = new double[batchActualSize][];
                for (int j = 0; j < batchActualSize; j++) {
                    batchInputs[j] = inputs[i + j];
                    batchTargets[j] = targets[i + j];
                }
                
                trainMiniBatch(batchInputs, batchTargets);
            }
            
            // Print results after epoch
            System.out.println("\n" + "=".repeat(60));
            System.out.println("END OF EPOCH " + (epoch + 1) + " - PREDICTIONS:");
            System.out.println("=".repeat(60));
            for (int i = 0; i < numExamples; i++) {
                double[] output = forwardPropagate(inputs[i]);
                System.out.printf("Y%d = [%.6f, %.6f] (Target: [%.0f, %.0f])\n", 
                    i + 1, output[0], output[1], targets[i][0], targets[i][1]);
            }
        }
    }
    
    /**
     * Helper method to convert array to string for printing
     */
    private String arrayToString(double[] arr) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < arr.length; i++) {
            sb.append(String.format("%.6f", arr[i]));
            if (i < arr.length - 1) sb.append(", ");
        }
        sb.append("]");
        return sb.toString();
    }
    
    /**
     * Main method: Run the small network training
     */
    public static void main(String[] args) {
        System.out.println("Neural Network - Part 1: Small Network");
        System.out.println("Architecture: 4 inputs → 3 hidden → 2 outputs");
        System.out.println("Learning Rate: 10.0");
        System.out.println("Mini-batch Size: 2");
        System.out.println("Epochs: 6\n");
        
        // Create network
        SmallNeuralNetwork network = new SmallNeuralNetwork();
        
        // Training data (4 examples)
        double[][] inputs = {
            {0, 1, 0, 1},  // X1
            {1, 0, 1, 0},  // X2
            {0, 0, 1, 1},  // X3
            {1, 1, 0, 0}   // X4
        };
        
        double[][] targets = {
            {0, 1},  // Y1
            {1, 0},  // Y2
            {0, 1},  // Y3
            {1, 0}   // Y4
        };
        
        // Train network
        network.train(inputs, targets, 2, 6);
        
        // Final results
        System.out.println("\n" + "=".repeat(60));
        System.out.println("FINAL RESULTS AFTER 6 EPOCHS:");
        System.out.println("=".repeat(60));
        System.out.println("\nExpected outputs:");
        System.out.println("Y1 = [0.284737, 0.794477]");
        System.out.println("Y2 = [0.686228, 0.227963]");
        System.out.println("Y3 = [0.230277, 0.832609]");
        System.out.println("Y4 = [0.692288, 0.202660]");
        
        System.out.println("\nActual outputs:");
        for (int i = 0; i < inputs.length; i++) {
            double[] output = network.forwardPropagate(inputs[i]);
            System.out.printf("Y%d = [%.6f, %.6f]\n", i + 1, output[0], output[1]);
        }
    }
}
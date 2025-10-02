/**
 * SimpleNN is a basic implementation of a single-layer neural network (perceptron) with sigmoid activation.
 * It supports training on binary classification tasks using stochastic gradient descent.
 *
 * <p>Features:
 * <ul>
 *   <li>Random initialization of weights and bias</li>
 *   <li>Sigmoid activation function</li>
 *   <li>Forward prediction for input arrays</li>
 *   <li>Training via backpropagation and weight updates</li>
 *   <li>Batch training over multiple epochs</li>
 * </ul>
 *
 * <p>Example usage:
 * <pre>
 *     double[][] inputs = {{0,0}, {0,1}, {1,0}, {1,1}};
 *     double[] targets = {0,0,0,1}; // AND logic gate
 *     SimpleNN nn = new SimpleNN(2, 0.4);
 *     nn.trainDataset(inputs, targets, 10000);
 *     double output = nn.predict(new double[]{1, 1});
 * </pre>
 *
 * <p>Methods:
 * <ul>
 *   <li>{@code SimpleNN(int input, double learningrate)} - Constructor to initialize the network</li>
 *   <li>{@code double predict(double[] inputs)} - Predicts output for given inputs</li>
 *   <li>{@code void train(double[] inputs, double target)} - Trains the network on a single example</li>
 *   <li>{@code void trainDataset(double[][] inputs, double[] targets, int epochs)} - Trains the network on a dataset</li>
 * </ul>
 *
 * <p>Note: This implementation is suitable for simple binary classification problems.
 */
public class SimpleNN{

    private double[] weights;
    private double bias;
    private double learningRate;

    public SimpleNN(int input, double learningrate){
    	this.learningRate = learningrate;
    	this.weights = new double[input];
    	this.bias = 0;
    	
    	//initialize random weights
    	for(int i=0; i<input; i++) {
    		weights[i] = Math.random()*2 -1;
    	}
    	bias = Math.random() *2-1; 	
    }
    
    private double sigmoid(double x)
    {
    	return 1.0/(1.0 + Math.exp(-x));
    }
    
    private double sigmoidDerivative(double x) {
    	return x*(1.0-x);
    }
    
    public double predict(double[] inputs) {
    	double sum = bias;
    	for(int i=0; i <inputs.length; i++) {
    		sum += inputs[i] * weights[i];
    	}
    	return sigmoid(sum);
    }
    
    public void train(double[] inputs, double target) {
    	double output = predict(inputs); //forward pass
    	double error = target-output; //error calculation
    	//backpropagation for weight adjustment
    	double delta = error * sigmoidDerivative(output);
    	
    	for(int i=0; i < weights.length; i++) {
    		weights[i] += learningRate*delta*inputs[i];
    	}
    	bias += learningRate*delta;
    }
    
    public void trainDataset(double[][] inputs, double[] targets, int epochs) {
    	for(int epoch=0; epoch < epochs; epoch++) {
    		double totalError=0;
    		for(int i=0; i<inputs.length; i++) {
    			double output = predict(inputs[i]);
    			totalError += Math.abs(targets[i] - output);
    			train(inputs[i], targets[i]);
    		}
    		if(epoch%1000 ==0) {
    			System.out.printf("Epoch %d, Average Error: %.4f\n", epoch, totalError/inputs.length);
    		}
    	}
    }
    
    public static void main(String[] args){
        double[][] inputs = {{0,0}, {0,1}, {1,0}, {1,1}};
        double[] targets = {0,0,0,1};
        SimpleNN nn = new SimpleNN(2,0.4);
        nn.trainDataset(inputs, targets, 10000);
        
     // Test the trained neuron
        System.out.println("\nTesting trained neuron:");
        for (int i = 0; i < inputs.length; i++) {
            double output = nn.predict(inputs[i]);
            System.out.printf("Input: [%.0f, %.0f] -> Output: %.4f (Target: %.0f)\n",
                inputs[i][0], inputs[i][1], output, targets[i]);
    	}
	}
}
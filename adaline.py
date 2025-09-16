import numpy as np
import matplotlib.pyplot as plt

class Adaline:
    def __init__(self, weights, inputs, learning_rate, bias, expected_results):
        self.weights = weights
        self.input = inputs
        self.learning_rate = learning_rate
        self.bias = bias
        self.expected_results: list[int] = expected_results

    def calculate_activation_potential(self, row) -> float:
        return np.dot(self.weights,self.input[row]) + self.bias

    def get_error(self, expected_result: int, obtained_result):
        return expected_result - obtained_result

    def calculate_new_values(self, obtained_error, row):
        weights = np.append(self.weights, self.bias)
        inputs = np.append(self.input[row], 1)
        scalar = self.learning_rate * obtained_error
        partial_result = scalar * inputs
        new_weights = weights + partial_result
        new_bias = new_weights[-1]
        new_weights = new_weights[:-1]
        return new_weights, new_bias

    def activation_function(self, result):
        return 1 if result > 0.15 else 0

    def execute_algorithm(self, iterations: int, use_step_function:bool = False, execute_with_iterations:bool=True):
        if execute_with_iterations:
            self.execute_with_iterations(iterations, use_step_function)
    
    def execute_with_tolerance(self, use_step_function: bool, tolerance:float=0.03):
        error = float('inf')
        while (error >= tolerance):
            for row in range(self.input.shape[0]):
                activation_potential = self.calculate_activation_potential(row)
                if use_step_function:
                    vn = self.activation_function(activation_potential)
                    error = self.get_error(
                        self.expected_results[row], vn)
                else:
                    error = self.get_error( self.expected_results[row], activation_potential)
                if error:
                    self.weights, self.bias = list(
                        self.calculate_new_values(error, row))

                print(f"""ENTRADA: {row+1}\nCalculated result = {activation_potential if not use_step_function else vn}\nExpected result = {self.expected_results[row]}\nError = {error}\nWeights = {self.weights}\nBias = {self.bias}\n---------------------------------------------------""")

    def execute_with_iterations(self, iterations: int, use_step_function: bool):
        errors_history: list[float] = []
        for iteration in range(iterations):
            for row in range(self.input.shape[0]):
                activation_potential = self.calculate_activation_potential(row)
                if type(activation_potential) != float:
                    activation_potential = float(activation_potential.item(0))
                if use_step_function:
                    print("Using step function")
                    vn = self.activation_function(activation_potential)
                    error = self.get_error(self.expected_results[row], vn)
                    errors_history.append(error)
                else:
                    error = self.get_error(self.expected_results[row], activation_potential)
                    errors_history.append(error)
                if error:
                    self.weights, self.bias = list(
                        self.calculate_new_values(error, row))

                print(f"""ENTRADA: {row+1} EPOCA: {iteration+1}\nCalculated result = {activation_potential if not use_step_function else vn}\nExpected result = {self.expected_results[row]}\nError = {error}\nWeights = {self.weights}\nBias = {self.bias}\n---------------------------------------------------""")
        self.plot_errors(error_history=errors_history, iterations=iterations)

    def plot_errors(self, error_history: list[float], iterations: int):
        # print(f"Errors: {error_history.sort(reverse=True)}")
        training_steps = range(len(error_history))
        plt.figure(figsize=(10,20))
        plt.plot(training_steps,error_history, color='red', label="Error per step")
        plt.ylabel("Error value")
        plt.xlabel("Iteration")
        plt.legend()
        plt.grid(True)
        plt.title("Error history")
        plt.savefig(f"error_history_{iterations}.eps", format="eps")
        plt.show()
        

if __name__ == "__main__":
    # ! Ejercicio 1
    weights = np.random.rand(1,3)
    print(weights)
    inputs = np.array([
    [0, 0, 0],
    [0, 0, 1],
    [0, 1, 0],
    [0, 1, 1],
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 0],
    [1, 1, 1]
    ])

    results = [0, 1, 2, 3, 4, 5, 6, 7]
    adaline = Adaline(learning_rate=0.3, bias=0,
                      weights=weights, inputs=inputs, expected_results=results)
    print("==================================================")
    print("10 STEPS")
    print("==================================================")
    adaline.execute_algorithm(execute_with_iterations=True, iterations=10)
    adaline2 = Adaline(learning_rate=0.5, bias=0.3,
                      weights=weights, inputs=inputs, expected_results=results)
    print("==================================================")
    print("20 EPOCHS")
    print("==================================================")
    adaline.execute_algorithm(execute_with_iterations=True, iterations=20)
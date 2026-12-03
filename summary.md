# Model Results and Evaluation

## 1. Linear Regression

### Results

| Metric | Value |
|---|---:|
| Initial loss | 168506.72 |
| Final training MSE | 239.28 |
| Final validation MSE | 214.40 |
| Test MSE | 211.07 |
| Test RMSE | £14.53k |

The training and validation costs decrease rapidly and stabilise after approximately 300 epochs, indicating convergence. The small difference between the final training and validation costs suggests that the model generalises well.

The learned parameters were converted back to their original units and compared with the parameters used to generate the synthetic dataset.

| Parameter | True value | Learned value |
|---|---:|---:|
| Floor area weight | 2.500 | 2.495 |
| Bedrooms weight | 15.000 | 15.218 |
| Bias | 50.000 | 48.961 |

The learned parameters closely match the original values, showing that the model has successfully approximated the underlying linear relationship. The test RMSE of £14.53k is also close to the noise standard deviation of £15k used during data generation.

Linear regression is suitable because the synthetic target is continuous and linearly dependent on the input features. However, real property prices depend on additional factors such as location, condition and property type, which are not considered by this model.

## 2. Logistic Regression

### Results

| Metric | Value |
|---|---:|
| Initial loss | 0.6931 |
| Final training loss | 0.3364 |
| Final validation loss | 0.3719 |
| Test loss | 0.3480 |
| Test accuracy | 80.67% |

The initial training duration of 1000 epochs was insufficient for convergence. Increasing this to 5000 epochs reduced both training and validation losses, which gradually stabilised. There is no clear evidence of overfitting.

The confusion matrix shows that 121 of the 150 test samples were correctly classified, with 18 false positives and 11 false negatives.

The learned decision boundary closely follows the true decision boundary used to generate the synthetic data, suggesting that the model has successfully learned the relationship between study hours, attendance and exam outcome.

Logistic regression is suitable because the target variable is binary and the underlying log-odds are a linear function of the input features.

The probabilistic generation of the target introduces overlap between the classes, limiting classification accuracy. Logistic regression is also limited to a linear decision boundary in the original feature space.

## 3. Multi-layer Perceptron

### Results

| Metric | Value |
|---|---:|
| Initial loss | 0.7843 |
| Final training loss | 0.0849 |
| Final validation loss | 0.0737 |
| Test loss | 0.1245 |
| Test accuracy | 93.33% |

The MLP initially converged slowly using a learning rate of 0.01. Increasing the number of epochs from 5000 to 20000 improved performance, but both costs continued to decrease towards the end of training.

Increasing the learning rate to 0.1 improved convergence significantly. Both training and validation costs largely stabilised within 20000 epochs, with no clear evidence of overfitting.

The learned decision boundary closely approximates the true circular boundary. The MLP is suitable for this dataset because the classes cannot be separated effectively using a single linear decision boundary.

The learned boundary is slightly polygonal due to the piecewise linear nature of ReLU and the limited number of hidden neurons. Increasing the number of hidden neurons could improve the approximation, although this would increase model complexity.

The Gaussian noise introduced during data generation also causes some overlap between the classes near the boundary.

## 4. Convolutional Neural Network

### Results

| Metric | Value |
|---|---:|
| Initial loss | 0.8417 |
| Final training loss | 0.0057 |
| Final validation loss | 0.0058 |
| Test loss | 0.0086 |
| Test accuracy | 100% |

The CNN was trained using mini-batch gradient descent with a batch size of 32, a learning rate of 0.05 and 100 epochs.

Training and validation costs decreased rapidly during the initial epochs and gradually stabilised close to zero. Both costs remained close throughout training, suggesting no significant overfitting.

The model correctly classified all 150 unseen test images, despite the Gaussian background noise.

Visualisation of the learned convolutional filters shows that some filters resemble the underlying letter patterns or parts of them. This demonstrates that the network has learned spatial features useful for classification.

The CNN is suitable because convolution preserves local spatial relationships and uses weight sharing to detect features at different positions. Global max pooling allows classification based on the presence of these features regardless of their location.

The manual convolution implementation was verified against a vectorised implementation. A numerical gradient check also confirmed the accuracy of one of the calculated convolutional weight gradients.

The main limitation is that the synthetic letters have fixed sizes and orientations. Although their positions and background noise vary, the model has not been tested on rotated, resized or distorted patterns. Introducing these variations or testing higher noise levels would provide a more thorough evaluation of generalisation.

## Overall Summary

All four models were implemented manually using NumPy and evaluated using independent training, validation and testing datasets.

Each model was selected to suit the characteristics of its synthetic dataset, demonstrating the progression from continuous linear prediction to nonlinear classification and spatial image classification.

All four models showed substantial reductions in loss during training. However, their performance metrics cannot be directly compared because they solve different problems with different datasets and levels of difficulty.
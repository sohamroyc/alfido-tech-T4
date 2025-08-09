# MNIST Handwritten Digit Classification with CNN

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)](https://tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)]()

This project implements a Convolutional Neural Network (CNN) using TensorFlow to classify handwritten digits from the MNIST dataset. The model achieves high accuracy through advanced techniques including data augmentation, batch normalization, and dropout regularization.

## 🚀 Features

- **Advanced CNN Architecture**: Multi-layer convolutional network with batch normalization and dropout
- **Data Augmentation**: Random rotation, zoom, and translation for better generalization
- **Comprehensive Evaluation**: Multiple metrics including accuracy, precision, recall, and F1-score
- **Visualization**: Training history plots, confusion matrix, and sample predictions
- **Model Persistence**: Save and load trained models
- **Early Stopping**: Prevents overfitting with automatic early stopping
- **Learning Rate Scheduling**: Adaptive learning rate reduction
- **Testing Suite**: Comprehensive test setup to verify environment and dependencies

## 📁 Project Structure

```
task4/
├── mnist_cnn.py          # Main implementation file
├── test_setup.py         # Test suite for environment verification
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── best_model.h5        # Best model weights (generated after training)
├── mnist_cnn_model.h5   # Final trained model (generated after training)
├── training_history.png # Training plots (generated after training)
├── confusion_matrix.png # Confusion matrix visualization (generated after training)
└── sample_predictions.png # Sample predictions visualization (generated after training)
```

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- At least 2GB RAM (4GB recommended)
- 500MB free disk space

### Step-by-Step Installation

1. **Clone or download the project files**
   ```bash
   git clone <repository-url>
   cd task4
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify TensorFlow installation**
   ```bash
   python -c "import tensorflow as tf; print(f'TensorFlow version: {tf.__version__}')"
   ```

## 🧪 Testing Your Setup

Before running the main training, test your environment:

```bash
python test_setup.py
```

This will verify:
- ✅ All required packages are installed
- ✅ TensorFlow is working correctly
- ✅ MNIST dataset can be loaded
- ✅ Model creation works
- ✅ Visualization libraries are functional

## 🚀 Usage

### Quick Start

Run the complete training and evaluation pipeline:

```bash
python mnist_cnn.py
```

This will:
- Load the MNIST dataset
- Create and train a CNN model
- Evaluate the model performance
- Generate visualizations
- Save the trained model

### Custom Usage

You can also use the `MNISTClassifier` class in your own scripts:

```python
from mnist_cnn import MNISTClassifier
import numpy as np

# Initialize classifier
classifier = MNISTClassifier()

# Load data
(x_train, y_train), (x_test, y_test) = classifier.load_data()

# Create and train model
classifier.create_model()
classifier.train_model(x_train, y_train, epochs=15, batch_size=64)

# Evaluate model
metrics, y_pred, y_pred_proba = classifier.evaluate_model(x_test, y_test)

# Generate visualizations
classifier.plot_training_history()
classifier.plot_confusion_matrix(np.argmax(y_test, axis=1), y_pred)
classifier.plot_sample_predictions(x_test, y_test)

# Save model
classifier.save_model('my_model.h5')
```

## 🏗️ Model Architecture

The CNN consists of:

### 1. Convolutional Blocks
- **3x3 convolutional layers** with ReLU activation
- **Batch normalization** for stable training
- **Max pooling** for dimensionality reduction
- **Dropout** for regularization

### 2. Dense Layers
- **Flatten layer** to convert spatial features to 1D
- **Dense layers** with ReLU activation
- **Batch normalization** and dropout
- **Softmax output layer** for classification

### 3. Training Features
- **Adam optimizer** with learning rate scheduling
- **Data augmentation** (rotation, zoom, translation)
- **Early stopping** to prevent overfitting
- **Model checkpointing** to save best weights

### Model Summary
```
Total params: 343,146 (1.31 MB)
Trainable params: 340,970 (1.30 MB)
Non-trainable params: 2,176 (8.50 KB)
```

## 📊 Expected Performance

With the current architecture and training parameters, you can expect:

| Metric | Value |
|--------|-------|
| **Test Accuracy** | ~99.2% - 99.5% |
| **Training Time** | ~10-15 minutes (CPU)<br>~2-3 minutes (GPU) |
| **Model Size** | ~2-3 MB |
| **Memory Usage** | ~2-4 GB RAM |

## 📁 Output Files

After running the script, you'll get:

| File | Description |
|------|-------------|
| `best_model.h5` | Model weights from the best validation performance |
| `mnist_cnn_model.h5` | Final trained model |
| `training_history.png` | Training and validation loss/accuracy plots |
| `confusion_matrix.png` | Confusion matrix visualization |
| `sample_predictions.png` | Sample predictions with true vs predicted labels |

## ⚙️ Customization

### Hyperparameters

You can modify the following parameters in the `main()` function:

```python
# Training parameters
epochs = 20              # Number of training epochs
batch_size = 128         # Batch size for training
validation_split = 0.2   # Fraction of training data for validation

# Model parameters
input_shape = (28, 28, 1)  # Input image shape
num_classes = 10           # Number of digit classes (0-9)
```

### Architecture Modifications

To modify the CNN architecture, edit the `create_model()` method:

```python
# Add more convolutional layers
tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),

# Change activation functions
tf.keras.layers.Conv2D(32, (3, 3), activation='swish'),

# Modify dropout rates
tf.keras.layers.Dropout(0.3),
```

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| **Memory Issues** | Reduce batch size or use fewer epochs |
| **Slow Training** | Enable GPU acceleration or reduce model complexity |
| **Import Errors** | Ensure all dependencies are installed correctly |
| **CUDA Issues** | Install appropriate TensorFlow version for your GPU |

### Performance Tips

- 🚀 Use GPU acceleration if available
- 📈 Increase batch size for faster training (if memory allows)
- 🎯 Reduce model complexity for faster inference
- ⚡ Use mixed precision training for better GPU utilization

### Error Messages

**"CUDA out of memory"**
```bash
# Reduce batch size in mnist_cnn.py
batch_size = 32  # Instead of 128
```

**"ImportError: No module named 'tensorflow'"**
```bash
pip install tensorflow
```

**"Protobuf version warnings"**
```bash
# These are warnings, not errors. Training will continue normally.
# To suppress: export TF_CPP_MIN_LOG_LEVEL=2
```

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| **TensorFlow** | >=2.13.0 | Deep learning framework |
| **NumPy** | >=1.21.0 | Numerical computing |
| **Matplotlib** | >=3.5.0 | Plotting and visualization |
| **Seaborn** | >=0.11.0 | Statistical data visualization |
| **Scikit-learn** | >=1.0.0 | Machine learning utilities |
| **Pandas** | >=1.3.0 | Data manipulation |

## 🧪 Testing

Run the comprehensive test suite:

```bash
python test_setup.py
```

The test suite checks:
- ✅ Package imports
- ✅ TensorFlow functionality
- ✅ MNIST data loading
- ✅ Model creation
- ✅ Visualization setup

## 📈 Results

### Sample Training Output
```
Epoch 1/20
375/375 [==============================] - 45s 120ms/step - loss: 0.2341 - accuracy: 0.9289 - val_loss: 0.0892 - val_accuracy: 0.9721

Epoch 20/20
375/375 [==============================] - 44s 118ms/step - loss: 0.0123 - accuracy: 0.9961 - val_loss: 0.0234 - val_accuracy: 0.9945

Test accuracy: 99.45%
```

### Performance Metrics
- **Accuracy**: 99.45%
- **Precision**: 99.44%
- **Recall**: 99.45%
- **F1-Score**: 99.44%

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Setup

```bash
# Clone the repository
git clone <repository-url>
cd task4

# Install development dependencies
pip install -r requirements.txt

# Run tests
python test_setup.py

# Run the main script
python mnist_cnn.py
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- MNIST dataset creators
- TensorFlow team for the excellent framework
- The open-source community for various libraries used

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Troubleshooting](#troubleshooting) section
2. Run the test suite: `python test_setup.py`
3. Open an issue on GitHub
4. Contact the maintainers

## 🔄 Version History

- **v1.0.0** - Initial release with CNN implementation
- **v1.1.0** - Added test suite and enhanced documentation
- **v1.2.0** - Improved model architecture and performance

---

**Happy Training! 🎉**

*This project demonstrates the power of Convolutional Neural Networks in image classification tasks using the classic MNIST dataset.*


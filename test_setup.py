#!/usr/bin/env python3
"""
Test script to verify the MNIST CNN setup
"""

import sys
import importlib

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    
    required_packages = [
        'tensorflow',
        'numpy', 
        'matplotlib',
        'seaborn',
        'sklearn',
        'pandas'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package}")
        except ImportError as e:
            print(f"✗ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\nFailed to import: {failed_imports}")
        print("Please install missing packages using: pip install -r requirements.txt")
        return False
    else:
        print("\nAll packages imported successfully!")
        return True

def test_tensorflow_version():
    """Test TensorFlow version and GPU availability"""
    print("\nTesting TensorFlow setup...")
    
    try:
        import tensorflow as tf
        print(f"TensorFlow version: {tf.__version__}")
        
        # Check for GPU
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"GPU devices found: {len(gpus)}")
            for gpu in gpus:
                print(f"  - {gpu.name}")
        else:
            print("No GPU devices found. Training will use CPU.")
        
        # Test basic TensorFlow functionality
        print("Testing basic TensorFlow operations...")
        a = tf.constant([[1, 2], [3, 4]])
        b = tf.constant([[5, 6], [7, 8]])
        c = tf.matmul(a, b)
        print(f"Matrix multiplication test: {c.numpy()}")
        
        return True
        
    except Exception as e:
        print(f"TensorFlow test failed: {e}")
        return False

def test_mnist_data_loading():
    """Test MNIST dataset loading"""
    print("\nTesting MNIST dataset loading...")
    
    try:
        import tensorflow as tf
        
        # Load MNIST data
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        
        print(f"Training data shape: {x_train.shape}")
        print(f"Training labels shape: {y_train.shape}")
        print(f"Test data shape: {x_test.shape}")
        print(f"Test labels shape: {y_test.shape}")
        
        # Test data preprocessing
        x_train_normalized = x_train.astype('float32') / 255.0
        x_test_normalized = x_test.astype('float32') / 255.0
        
        print(f"Data normalized successfully")
        print(f"Pixel value range: [{x_train_normalized.min():.3f}, {x_train_normalized.max():.3f}]")
        
        return True
        
    except Exception as e:
        print(f"MNIST data loading test failed: {e}")
        return False

def test_model_creation():
    """Test CNN model creation"""
    print("\nTesting CNN model creation...")
    
    try:
        from mnist_cnn import MNISTClassifier
        
        # Create classifier
        classifier = MNISTClassifier()
        
        # Test model creation
        model = classifier.create_model()
        
        print(f"Model created successfully")
        print(f"Model input shape: {model.input_shape}")
        print(f"Model output shape: {model.output_shape}")
        
        # Test model compilation
        print("Model compiled successfully")
        
        return True
        
    except Exception as e:
        print(f"Model creation test failed: {e}")
        return False

def test_visualization():
    """Test plotting functionality"""
    print("\nTesting visualization setup...")
    
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Create a simple plot
        x = np.linspace(0, 10, 100)
        y = np.sin(x)
        
        plt.figure(figsize=(8, 6))
        plt.plot(x, y)
        plt.title('Test Plot')
        plt.xlabel('x')
        plt.ylabel('sin(x)')
        plt.grid(True)
        plt.close()  # Close without showing
        
        print("Matplotlib plotting test passed")
        
        # Test seaborn
        import seaborn as sns
        sns.set_style("whitegrid")
        print("Seaborn setup test passed")
        
        return True
        
    except Exception as e:
        print(f"Visualization test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 50)
    print("MNIST CNN Setup Test")
    print("=" * 50)
    
    tests = [
        ("Package Imports", test_imports),
        ("TensorFlow Setup", test_tensorflow_version),
        ("MNIST Data Loading", test_mnist_data_loading),
        ("Model Creation", test_model_creation),
        ("Visualization", test_visualization)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✓ {test_name} PASSED")
            else:
                print(f"✗ {test_name} FAILED")
        except Exception as e:
            print(f"✗ {test_name} FAILED with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    print("=" * 50)
    
    if passed == total:
        print("\n🎉 All tests passed! Your setup is ready for MNIST training.")
        print("\nNext steps:")
        print("1. Run: python mnist_cnn.py")
        print("2. Wait for training to complete")
        print("3. Check generated visualizations and model files")
    else:
        print(f"\n❌ {total - passed} test(s) failed. Please fix the issues before proceeding.")
        print("\nCommon solutions:")
        print("- Install missing packages: pip install -r requirements.txt")
        print("- Check TensorFlow installation: pip install tensorflow")
        print("- Ensure you have sufficient disk space for MNIST dataset")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from mnist_cnn import MNISTClassifier
import os

def load_and_preprocess_image(image_path):
    """
    Load and preprocess a single image for prediction
    
    Args:
        image_path: Path to the image file
        
    Returns:
        numpy.ndarray: Preprocessed image ready for prediction
    """
    # Load image
    img = tf.keras.preprocessing.image.load_img(
        image_path, 
        color_mode='grayscale', 
        target_size=(28, 28)
    )
    
    # Convert to array
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    
    # Normalize pixel values
    img_array = img_array / 255.0
    
    # Reshape for model input
    img_array = img_array.reshape(1, 28, 28, 1)
    
    return img_array

def predict_digit(model, image_array):
    """
    Predict digit from preprocessed image
    
    Args:
        model: Trained TensorFlow model
        image_array: Preprocessed image array
        
    Returns:
        tuple: (predicted_digit, confidence_score)
    """
    # Make prediction
    prediction = model.predict(image_array, verbose=0)
    
    # Get predicted digit and confidence
    predicted_digit = np.argmax(prediction[0])
    confidence = np.max(prediction[0])
    
    return predicted_digit, confidence

def plot_prediction(image_array, predicted_digit, confidence, true_digit=None):
    """
    Plot the image with prediction results
    
    Args:
        image_array: Preprocessed image array
        predicted_digit: Predicted digit
        confidence: Confidence score
        true_digit: True digit (if available)
    """
    plt.figure(figsize=(8, 6))
    
    # Plot image
    plt.subplot(1, 2, 1)
    plt.imshow(image_array.reshape(28, 28), cmap='gray')
    plt.title('Input Image')
    plt.axis('off')
    
    # Plot prediction results
    plt.subplot(1, 2, 2)
    digits = list(range(10))
    plt.bar(digits, prediction[0])
    plt.xlabel('Digit')
    plt.ylabel('Probability')
    plt.title(f'Prediction: {predicted_digit} (Confidence: {confidence:.3f})')
    plt.xticks(digits)
    
    if true_digit is not None:
        plt.title(f'True: {true_digit}, Pred: {predicted_digit} (Conf: {confidence:.3f})')
    
    plt.tight_layout()
    plt.show()

def interactive_demo():
    """
    Interactive demo for testing the model with user input
    """
    print("=" * 50)
    print("MNIST Digit Classification Demo")
    print("=" * 50)
    
    # Initialize classifier
    classifier = MNISTClassifier()
    
    # Check if trained model exists
    model_path = 'mnist_cnn_model.h5'
    if os.path.exists(model_path):
        print(f"Loading trained model from {model_path}...")
        classifier.load_model(model_path)
    else:
        print("No trained model found. Please run mnist_cnn.py first to train the model.")
        return
    
    while True:
        print("\nOptions:")
        print("1. Test with sample from MNIST test set")
        print("2. Test with custom image file")
        print("3. Batch prediction on test set")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            # Test with sample from MNIST test set
            print("\nLoading MNIST test data...")
            (_, _), (x_test, y_test) = classifier.load_data()
            
            # Get random sample
            sample_idx = np.random.randint(0, len(x_test))
            sample_image = x_test[sample_idx:sample_idx+1]
            true_digit = np.argmax(y_test[sample_idx])
            
            # Make prediction
            predicted_digit, confidence = predict_digit(classifier.model, sample_image)
            
            print(f"True digit: {true_digit}")
            print(f"Predicted digit: {predicted_digit}")
            print(f"Confidence: {confidence:.3f}")
            
            # Plot results
            plot_prediction(sample_image, predicted_digit, confidence, true_digit)
            
        elif choice == '2':
            # Test with custom image file
            image_path = input("Enter path to image file: ").strip()
            
            if not os.path.exists(image_path):
                print("File not found!")
                continue
            
            try:
                # Load and preprocess image
                image_array = load_and_preprocess_image(image_path)
                
                # Make prediction
                predicted_digit, confidence = predict_digit(classifier.model, image_array)
                
                print(f"Predicted digit: {predicted_digit}")
                print(f"Confidence: {confidence:.3f}")
                
                # Plot results
                plot_prediction(image_array, predicted_digit, confidence)
                
            except Exception as e:
                print(f"Error processing image: {e}")
                
        elif choice == '3':
            # Batch prediction on test set
            print("\nRunning batch prediction on test set...")
            (_, _), (x_test, y_test) = classifier.load_data()
            
            # Evaluate model
            metrics, y_pred, y_pred_proba = classifier.evaluate_model(x_test, y_test)
            
            print(f"\nBatch Prediction Results:")
            print(f"Accuracy: {metrics['test_accuracy']:.4f}")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall: {metrics['recall']:.4f}")
            print(f"F1 Score: {metrics['f1_score']:.4f}")
            
            # Show some sample predictions
            print("\nSample predictions:")
            for i in range(5):
                true_digit = np.argmax(y_test[i])
                pred_digit = y_pred[i]
                confidence = np.max(y_pred_proba[i])
                status = "✓" if true_digit == pred_digit else "✗"
                print(f"Sample {i+1}: True={true_digit}, Pred={pred_digit}, Conf={confidence:.3f} {status}")
            
        elif choice == '4':
            print("Goodbye!")
            break
            
        else:
            print("Invalid choice. Please enter 1-4.")

def create_sample_images():
    """
    Create sample handwritten digit images for testing
    """
    print("Creating sample images for testing...")
    
    # Load MNIST test data
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Create directory for sample images
    os.makedirs('sample_images', exist_ok=True)
    
    # Save some sample images
    for i in range(10):
        # Get first occurrence of each digit
        digit_indices = np.where(np.argmax(y_test, axis=1) == i)[0]
        if len(digit_indices) > 0:
            sample_idx = digit_indices[0]
            sample_image = x_test[sample_idx]
            
            # Save image
            plt.imsave(f'sample_images/digit_{i}.png', sample_image, cmap='gray')
            print(f"Saved sample_images/digit_{i}.png")
    
    print("Sample images created in 'sample_images' directory")

if __name__ == "__main__":
    # Create sample images for testing
    create_sample_images()
    
    # Run interactive demo
    interactive_demo()


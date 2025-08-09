import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import os

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class MNISTClassifier:
    def __init__(self, input_shape=(28, 28, 1), num_classes=10):
        """
        Initialize the MNIST Classifier
        
        Args:
            input_shape: Shape of input images (height, width, channels)
            num_classes: Number of classes to predict
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        
    def load_data(self):
        """
        Load and preprocess MNIST dataset
        
        Returns:
            tuple: (x_train, y_train), (x_test, y_test)
        """
        print("Loading MNIST dataset...")
        
        # Load MNIST dataset
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        
        # Normalize pixel values to [0, 1]
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # Reshape for CNN (add channel dimension)
        x_train = x_train.reshape(-1, 28, 28, 1)
        x_test = x_test.reshape(-1, 28, 28, 1)
        
        # Convert labels to categorical
        y_train = tf.keras.utils.to_categorical(y_train, self.num_classes)
        y_test = tf.keras.utils.to_categorical(y_test, self.num_classes)
        
        print(f"Training set shape: {x_train.shape}")
        print(f"Test set shape: {x_test.shape}")
        print(f"Number of classes: {self.num_classes}")
        
        return (x_train, y_train), (x_test, y_test)
    
    def create_model(self):
        """
        Create a CNN model for MNIST classification
        
        Returns:
            tf.keras.Model: Compiled CNN model
        """
        print("Creating CNN model...")
        
        model = tf.keras.Sequential([
            # First Convolutional Block
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            # Second Convolutional Block
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            # Third Convolutional Block
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            # Flatten and Dense Layers
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile the model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Print model summary
        model.summary()
        
        self.model = model
        return model
    
    def train_model(self, x_train, y_train, x_val=None, y_val=None, 
                   epochs=20, batch_size=128, validation_split=0.2):
        """
        Train the CNN model
        
        Args:
            x_train: Training images
            y_train: Training labels
            x_val: Validation images (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of training data to use for validation
        """
        print(f"Training model for {epochs} epochs with batch size {batch_size}...")
        
        # Split data for validation if not provided
        if x_val is None or y_val is None:
            split_idx = int(len(x_train) * (1 - validation_split))
            x_train_split = x_train[:split_idx]
            y_train_split = y_train[:split_idx]
            x_val = x_train[split_idx:]
            y_val = y_train[split_idx:]
        else:
            x_train_split = x_train
            y_train_split = y_train
        
        # Data augmentation for better generalization
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
        ])
        
        # Create training data with augmentation
        train_dataset = tf.data.Dataset.from_tensor_slices((x_train_split, y_train_split))
        train_dataset = train_dataset.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        train_dataset = train_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        # Create validation dataset
        val_dataset = tf.data.Dataset.from_tensor_slices((x_val, y_val))
        val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        # Callbacks for better training
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7
            ),
            tf.keras.callbacks.ModelCheckpoint(
                'best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
    
    def evaluate_model(self, x_test, y_test):
        """
        Evaluate the trained model on test data
        
        Args:
            x_test: Test images
            y_test: Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        print("Evaluating model on test data...")
        
        # Evaluate the model
        test_loss, test_accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        
        # Get predictions
        y_pred_proba = self.model.predict(x_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        # Calculate additional metrics
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        metrics = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        return metrics, y_pred, y_pred_proba
    
    def plot_training_history(self):
        """Plot training history (loss and accuracy)"""
        if self.history is None:
            print("No training history available. Train the model first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot training & validation loss
        ax1.plot(self.history.history['loss'], label='Training Loss')
        ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot training & validation accuracy
        ax2.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax2.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=range(10), yticklabels=range(10))
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_sample_predictions(self, x_test, y_test, num_samples=16):
        """Plot sample predictions with their true and predicted labels"""
        # Get predictions for a subset of test data
        y_pred_proba = self.model.predict(x_test[:num_samples], verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test[:num_samples], axis=1)
        
        # Create subplot
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.ravel()
        
        for i in range(num_samples):
            axes[i].imshow(x_test[i].reshape(28, 28), cmap='gray')
            axes[i].set_title(f'True: {y_true[i]}\nPred: {y_pred[i]}')
            axes[i].axis('off')
            
            # Color code based on prediction correctness
            if y_true[i] == y_pred[i]:
                axes[i].set_title(f'True: {y_true[i]}\nPred: {y_pred[i]}', color='green')
            else:
                axes[i].set_title(f'True: {y_true[i]}\nPred: {y_pred[i]}', color='red')
        
        plt.tight_layout()
        plt.savefig('sample_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath='mnist_cnn_model.h5'):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='mnist_cnn_model.h5'):
        """Load a trained model"""
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

def main():
    """Main function to run the MNIST classification"""
    print("=" * 50)
    print("MNIST Handwritten Digit Classification with CNN")
    print("=" * 50)
    
    # Initialize the classifier
    classifier = MNISTClassifier()
    
    # Load data
    (x_train, y_train), (x_test, y_test) = classifier.load_data()
    
    # Create and train the model
    classifier.create_model()
    classifier.train_model(x_train, y_train, epochs=20, batch_size=128)
    
    # Evaluate the model
    metrics, y_pred, y_pred_proba = classifier.evaluate_model(x_test, y_test)
    
    # Plot results
    classifier.plot_training_history()
    classifier.plot_confusion_matrix(np.argmax(y_test, axis=1), y_pred)
    classifier.plot_sample_predictions(x_test, y_test)
    
    # Save the model
    classifier.save_model()
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(np.argmax(y_test, axis=1), y_pred))
    
    print("\n" + "=" * 50)
    print("Training and evaluation completed!")
    print("=" * 50)

if __name__ == "__main__":
    main()

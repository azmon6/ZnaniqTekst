import matplotlib.pyplot as plt

# Epochs
epochs = list(range(1, 16))

# Train and Validation Accuracy
train_acc = [0.84, 0.88, 0.92, 0.95, 0.97, 0.97, 0.97, 0.98, 0.98, 0.98, 0.96, 0.96, 0.98, 0.98, 0.96]
val_acc   = [0.86, 0.86, 0.87, 0.87, 0.86, 0.86, 0.85, 0.86, 0.86, 0.86, 0.85, 0.85, 0.84, 0.84, 0.82]

plt.figure(figsize=(10,6))
plt.plot(epochs, train_acc, marker='o', label='Train Accuracy')
plt.plot(epochs, val_acc, marker='o', label='Validation Accuracy')
plt.title('Train vs Validation Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.xticks(epochs)
plt.ylim(0.6, 1.0)  # Clamp y-axis between 0.6 and 1
plt.grid(True)
plt.legend()
plt.show()
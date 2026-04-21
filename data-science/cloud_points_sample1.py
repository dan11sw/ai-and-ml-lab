import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

num_samples_per_class = 1000
negative_samples = np.random.multivariate_normal(
    mean=[0, 3],                # Среднее значение
    cov=[[1, 0.5], [0.5, 1]],   # Ковариационная матрица
    size=num_samples_per_class
)

positive_samples = np.random.multivariate_normal(
    mean=[3, 0],
    cov=[[1, 0.5], [0.5, 1]],
    size=num_samples_per_class
)

# Объединение облаков точек
inputs = np.vstack((negative_samples, positive_samples)).astype(np.float32)

# Создание целевых меток
targets = np.vstack((np.zeros((num_samples_per_class, 1), dtype="float32"),
                     np.ones((num_samples_per_class, 1), dtype="float32")))

plt.scatter(inputs[:, 0], inputs[:, 1], c=targets[:, 0])
plt.show()

input_dim = 2
output_dim = 1
predictions = []

W = tf.Variable(initial_value=tf.random.uniform(shape=(input_dim, output_dim)))
b = tf.Variable(initial_value=tf.zeros(shape=(output_dim,)))


# Функция прямого прохода
def model(input_data, local_w, local_b):
    # Для линейного классификатора:
    # prediction = [[w1], [w1]] * [x, y] + b = w1 * x + w2 * y + b
    return tf.matmul(input_data, local_w) + local_b


# Функция потерь
def square_loss(targets, predictions):
    per_sample_losses = tf.square(targets - predictions)
    return tf.reduce_mean(per_sample_losses)


learning_rate = 0.1


def training_step(inputs, targets, local_w, local_b):
    global predictions

    with tf.GradientTape() as tape:
        predictions = model(inputs, local_w, local_b)
        loss = square_loss(predictions, targets)

    grad_loss_wrt_W, grad_loss_wrt_b = tape.gradient(loss, [local_w, local_b])

    local_w.assign_sub(grad_loss_wrt_W * learning_rate)
    b.assign_sub(grad_loss_wrt_b * learning_rate)

    return loss


for step in range(40):
    loss = training_step(inputs, targets, W, b)
    print(f"Loss at step {step}: {loss:.4f}")

x = np.linspace(-1, 4, 100)
y = -W[0] / W[1] * x + (0.5 - b) / W[1]

plt.plot(x, y, "-r")
plt.scatter(inputs[:, 0], inputs[:, 1], c=predictions[:, 0] > 0.5)
plt.show()





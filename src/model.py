from tensorflow import keras


def build_cnn(n_features, lr=1e-3, dropout=0.3):
    """Input(n_features,1) -> Conv1D(64)->BN->Pool -> Conv1D(128)->BN->Pool
    -> Dropout -> Flatten -> Dense(64) -> Dropout -> Dense(1, sigmoid).
    Jika n_features < 16, MaxPool kedua dihilangkan."""
    layers = [
        keras.Input(shape=(n_features, 1)),
        keras.layers.Conv1D(64, 3, padding="same", activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(128, 3, padding="same", activation="relu"),
        keras.layers.BatchNormalization(),
    ]
    if n_features >= 16:
        layers.append(keras.layers.MaxPooling1D(2))
    layers += [
        keras.layers.Dropout(dropout),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(1, activation="sigmoid"),
    ]
    model = keras.Sequential(layers)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return model

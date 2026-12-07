import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier

from breast_cancer_classifier.schemas import RandomForestConfig


class RandomForestWrapped:
    def __init__(self, config: RandomForestConfig):
        self.config = config
        self.model: RandomForestClassifier | None = None

        self.try_load_model()

    def try_load_model(self) -> bool:
        model_path = self.config.model_path
        if model_path.exists():
            self.model = joblib.load(model_path)
            return True
        return False

    def save_model(self, model_path_override=None):
        if self.model is None:
            raise ValueError("Cannot save: no model has been trained or loaded.")

        model_path = self.config.model_path
        joblib.dump(self.model, model_path)

    def train(self, X_train, y_train, overwrite_model=False):
        config = self.config

        if self.model is not None and not overwrite_model:
            raise ValueError(
                "Model has already been loaded or trained, to overwrite the me model the overwrite_model argument needs to be explicitly set to True."
            )

        # Create model
        model = RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            random_state=config.random_state,
            n_jobs=config.n_jobs,
        )

        # Train
        model.fit(X_train, y_train)
        self.model = model

    def predict(self, X_test) -> np.ndarray:
        if self.model is None:
            raise ValueError(
                "Model has to be either loaded or trained before evaluation"
            )
        # Predict
        y_pred = self.model.predict(X_test)
        return y_pred

    def predict_proba(self, X_test) -> np.ndarray:
        if self.model is None:
            raise ValueError(
                "Model has to be either loaded or trained before evaluation"
            )
        y_prob: np.ndarray = np.asarray(self.model.predict_proba(X_test))
        return y_prob[:, 1]

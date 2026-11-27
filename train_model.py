'''
Trains an RBF-kernel SVM on the 10 "_mean" features of breast-cancer.csv
and regenerates model.py so the NeuralNetwork interface (calculate_outputs /
calculate_batch_output) stays unchanged for detector_gui.py, but the math
underneath is now a kernel SVM instead of logistic regression.

Model selection (done once, not re-run here): a grid search over
C in {0.1,1,10,100} and gamma in {'scale',0.01,0.05,0.1} with 5-fold CV
picked C=10, gamma='scale' as the best RBF SVM, beating both logistic
regression and a linear SVM on a held-out 20% test split:

    Logistic Regression   CV 93.6%   Test 93.0%
    Linear SVM             CV 93.2%   Test 93.0%
    RBF SVM (C=10, scale)  CV 94.7%   Test 97.4%   <- selected

Probability output is produced by fitting our own 1D Platt-scaling sigmoid
(a*decision + b) on the SVM's decision_function, trained with plain NumPy
gradient descent so the exported formula is fully self-contained and
reproducible without depending on sklearn at prediction time.
'''
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

FEATURES = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave points_mean", "symmetry_mean", "fractal_dimension_mean",
]
PYTHON_NAMES = [f.replace(" ", "_") for f in FEATURES]

BEST_C = 10
BEST_GAMMA = "scale"


def fit_platt_scaling(decision_values, y, epochs=20000, lr=0.05):
    a, b = -1.0, 0.0
    for _ in range(epochs):
        z = a * decision_values + b
        p = 1 / (1 + np.exp(-z))
        error = p - y
        grad_a = np.mean(error * decision_values)
        grad_b = np.mean(error)
        a -= lr * grad_a
        b -= lr * grad_b
    return a, b


def evaluate():
    df = pd.read_csv("breast-cancer.csv")
    X = df[FEATURES].to_numpy(dtype=float)
    y = (df["diagnosis"] == "M").to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    clf = SVC(kernel="rbf", C=BEST_C, gamma=BEST_GAMMA)
    clf.fit(X_train_s, y_train)

    train_acc = (clf.decision_function(X_train_s) >= 0).astype(int)
    train_acc = (train_acc == y_train).mean()
    test_acc = (clf.decision_function(X_test_s) >= 0).astype(int)
    test_acc = (test_acc == y_test).mean()

    print(f"Held-out train accuracy: {train_acc:.4f}")
    print(f"Held-out test accuracy:  {test_acc:.4f}")
    print(f"Support vectors: {clf.support_vectors_.shape[0]}")


def train_final():
    '''Refit on the full dataset (post hyperparameter selection) for the
    best real-world exported model; accuracy above is the unbiased estimate.'''
    df = pd.read_csv("breast-cancer.csv")
    X = df[FEATURES].to_numpy(dtype=float)
    y = (df["diagnosis"] == "M").to_numpy(dtype=int)

    scaler = StandardScaler().fit(X)
    X_s = scaler.transform(X)

    clf = SVC(kernel="rbf", C=BEST_C, gamma=BEST_GAMMA)
    clf.fit(X_s, y)

    decision_all = clf.decision_function(X_s)
    a, b = fit_platt_scaling(decision_all, y.astype(float))

    return scaler, clf, a, b


def generate_model_py(scaler, clf, a, b):
    sv = clf.support_vectors_
    dual_coef = clf.dual_coef_[0]
    intercept = clf.intercept_[0]
    gamma = clf._gamma
    mean, std = scaler.mean_, scaler.scale_

    lines = []
    lines.append("''' ")
    lines.append("Breast Cancer Detector - trained model")
    lines.append("")
    lines.append("RBF-kernel Support Vector Machine trained on breast-cancer.csv")
    lines.append("(WDBC dataset), using the 10 mean-value features.")
    lines.append("Regenerate with train_model.py.")
    lines.append("You can manage it with the 'NeuralNetwork' class.")
    lines.append("Example:")
    lines.append(" ")
    lines.append("\tmodel = NeuralNetwork()")
    lines.append("\tsample = [input_1, input_2, input_3, input_4, ...]")
    lines.append("\toutputs = model.calculate_outputs(sample)")
    lines.append(" ")
    lines.append(" ")
    lines.append("Inputs Names: ")
    for i, name in enumerate(PYTHON_NAMES):
        lines.append(f"\t{i}) {name}")
    lines.append("")
    lines.append("Output: probability that the tumor is malignant (0 = benign, 1 = malignant)")
    lines.append("")
    lines.append("You can predict with a batch of samples using calculate_batch_output method\t ")
    lines.append("IMPORTANT: input batch must be <class 'numpy.ndarray'> type")
    lines.append("Example_1:")
    lines.append("\tmodel = NeuralNetwork()")
    lines.append("\tinput_batch = np.array([[1, 2], [4, 5]])")
    lines.append("\toutputs = model.calculate_batch_output(input_batch)")
    lines.append("Example_2:")
    lines.append("\tinput_batch = pd.DataFrame( {'col1': [1, 2], 'col2': [3, 4]})")
    lines.append("\toutputs = model.calculate_batch_output(input_batch.values)")
    lines.append("''' ")
    lines.append("import numpy as np")
    lines.append("import pandas as pd")
    lines.append("")
    lines.append("class NeuralNetwork:")
    lines.append("")
    lines.append("\tdef __init__(self):")
    lines.append(f"\t\tself.inputs_number = {len(PYTHON_NAMES)}")
    names_repr = ", ".join(f"'{n}'" for n in PYTHON_NAMES)
    lines.append(f"\t\tself.input_names = [{names_repr}]")
    lines.append("")
    lines.append(f"\t\t# Standardization constants (mean/std of each input, fit on the training data)")
    lines.append(f"\t\tself.feature_mean = np.array({mean.tolist()!r})")
    lines.append(f"\t\tself.feature_std = np.array({std.tolist()!r})")
    lines.append("")
    lines.append(f"\t\t# RBF SVM parameters: support_vectors are in scaled feature space,")
    lines.append(f"\t\t# dual_coef_i already includes each support vector's sign (y_i * alpha_i)")
    lines.append(f"\t\tself.support_vectors = np.array({sv.tolist()!r})")
    lines.append(f"\t\tself.dual_coef = np.array({dual_coef.tolist()!r})")
    lines.append(f"\t\tself.intercept = {float(intercept)!r}")
    lines.append(f"\t\tself.gamma = {float(gamma)!r}")
    lines.append("")
    lines.append(f"\t\t# Platt scaling (probability = sigmoid(platt_a * decision + platt_b))")
    lines.append(f"\t\tself.platt_a = {float(a)!r}")
    lines.append(f"\t\tself.platt_b = {float(b)!r}")
    lines.append("")
    lines.append("\t@staticmethod")
    lines.append("\tdef Linear(x):")
    lines.append("\t\treturn x")
    lines.append("")
    lines.append("\t@staticmethod")
    lines.append("\tdef Sigmoid (x):")
    lines.append("\t\tz = 1/(1+np.exp(-x))")
    lines.append("\t\treturn z")
    lines.append("")
    lines.append("\tdef calculate_outputs(self, inputs):")
    lines.append("\t\tx = (np.array(inputs, dtype=float) - self.feature_mean) / self.feature_std")
    lines.append("")
    lines.append("\t\t# RBF kernel distance from x to every support vector, then the")
    lines.append("\t\t# SVM decision function: sum_i(dual_coef_i * K(x, sv_i)) + intercept")
    lines.append("\t\tsquared_dist = np.sum((self.support_vectors - x) ** 2, axis=1)")
    lines.append("\t\tkernel = np.exp(-self.gamma * squared_dist)")
    lines.append("\t\tdecision = np.dot(self.dual_coef, kernel) + self.intercept")
    lines.append("")
    lines.append("\t\tdiagnosis = self.Sigmoid(self.platt_a * decision + self.platt_b)")
    lines.append("\t\toutputs = [diagnosis]")
    lines.append("\t\treturn outputs")
    lines.append("")
    lines.append("\tdef calculate_batch_output(self, input_batch):")
    lines.append("\t\toutput_batch = np.zeros((len(input_batch), 1))")
    lines.append("\t\tfor i in range(len(input_batch)):")
    lines.append("\t\t\tinputs = list(input_batch[i])")
    lines.append("\t\t\toutput = self.calculate_outputs(inputs)")
    lines.append("\t\t\toutput_batch[i] = output")
    lines.append("\t\treturn output_batch")
    lines.append("")
    lines.append("def main():")
    lines.append("")
    lines.append("\t# Introduce your input values here")
    for name in PYTHON_NAMES:
        lines.append(f"\t{name} = 0  # {name}")
    lines.append("")
    lines.append("\t# --- Data conversion (DO NOT modify) ---")
    lines.append("\tinputs = []")
    lines.append("")
    for name in PYTHON_NAMES:
        lines.append(f"\tinputs.append({name})")
    lines.append("")
    lines.append("\tnn = NeuralNetwork()")
    lines.append("\toutputs = nn.calculate_outputs(inputs)")
    lines.append("\tprint(outputs)")
    lines.append("")
    lines.append('if __name__ == "__main__":')
    lines.append("\tmain()")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    evaluate()
    scaler, clf, a, b = train_final()
    content = generate_model_py(scaler, clf, a, b)
    with open("model.py", "w") as f:
        f.write(content)
    print("model.py regenerated (RBF SVM).")

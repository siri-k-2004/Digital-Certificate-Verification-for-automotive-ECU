import os
import numpy as np
from datetime import datetime, timedelta, timezone
import matplotlib.pyplot as plt

from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa, padding

from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix, ConfusionMatrixDisplay, classification_report

# --- Directories ---
BASE_DIR = "certs"
VALID_DIR = os.path.join(BASE_DIR, "valid")
INVALID_DIR = os.path.join(BASE_DIR, "invalid")
os.makedirs(VALID_DIR, exist_ok=True)
os.makedirs(INVALID_DIR, exist_ok=True)

# --- Key/Cert Functions ---
def generate_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)

def save_key_cert(key, cert, key_path, cert_path):
    with open(key_path, "wb") as f:
        f.write(key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption()
        ))
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(encoding=serialization.Encoding.PEM))

def generate_ca():
    ca_key = generate_key()
    ca_name = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, u"US"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, u"Trusted Auto CA"),
        x509.NameAttribute(NameOID.COMMON_NAME, u"Trusted Auto Root CA"),
    ])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.utcnow())
        .not_valid_after(datetime.utcnow() + timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(private_key=ca_key, algorithm=hashes.SHA256())
    )
    save_key_cert(ca_key, ca_cert, os.path.join(BASE_DIR, "ca_key.pem"), os.path.join(BASE_DIR, "ca_cert.pem"))
    return ca_key, ca_cert

def create_certificate(subject_name, issuer_name, issuer_key, public_key, is_ca=False, not_before=None, not_after=None, add_basic_constraints=True, signature_algo=hashes.SHA256(), serial=None):
    builder = x509.CertificateBuilder()
    builder = builder.subject_name(subject_name)
    builder = builder.issuer_name(issuer_name)
    builder = builder.public_key(public_key)
    builder = builder.serial_number(serial or x509.random_serial_number())
    builder = builder.not_valid_before(not_before or (datetime.utcnow() - timedelta(days=1)))
    builder = builder.not_valid_after(not_after or (datetime.utcnow() + timedelta(days=365)))
    if add_basic_constraints:
        builder = builder.add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True)
    return builder.sign(private_key=issuer_key, algorithm=signature_algo)

def generate_ecu_metadata(index):
    return {
        "CN": f"ECU-{index:03}",
        "O": f"Manufacturer-{(index % 5) + 1}",
        "C": "US"
    }

# --- Generate Certificates ---
print(" Generating Root CA...")
ca_key, ca_cert = generate_ca()

print("\n Generating VALID certificates...")
for i in range(1, 101):
    key = generate_key()
    meta = generate_ecu_metadata(i)
    subject = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, meta["C"]),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, meta["O"]),
        x509.NameAttribute(NameOID.COMMON_NAME, meta["CN"]),
    ])
    cert = create_certificate(subject, ca_cert.subject, ca_key, key.public_key())
    save_key_cert(key, cert,
                  os.path.join(VALID_DIR, f"valid_ecu_{i:03}_key.pem"),
                  os.path.join(VALID_DIR, f"valid_ecu_{i:03}.pem"))

print("\n Generating INVALID certificates...")
for i in range(1, 101):
    try:
        key = generate_key()
        meta = generate_ecu_metadata(i + 100)
        subject = x509.Name([
            x509.NameAttribute(NameOID.COUNTRY_NAME, meta["C"]),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, meta["O"]),
            x509.NameAttribute(NameOID.COMMON_NAME, meta["CN"]),
        ])
        reason = i % 7
        if reason == 0:
            cert = create_certificate(subject, subject, key, key.public_key())
        elif reason == 1:
            wrong_key = generate_key()
            cert = create_certificate(subject, ca_cert.subject, wrong_key, key.public_key())
        elif reason == 2:
            cert = create_certificate(subject, ca_cert.subject, ca_key, key.public_key(),
                                      not_before=datetime.utcnow() - timedelta(days=400),
                                      not_after=datetime.utcnow() - timedelta(days=10))
        elif reason == 3:
            cert = create_certificate(subject, ca_cert.subject, ca_key, key.public_key(),
                                      not_before=datetime.utcnow() + timedelta(days=5),
                                      not_after=datetime.utcnow() + timedelta(days=370))
        elif reason == 4:
            cert = create_certificate(subject, ca_cert.subject, ca_key, key.public_key(), add_basic_constraints=False)
        elif reason == 5:
            cert = create_certificate(subject, ca_cert.subject, ca_key, key.public_key(), is_ca=True)
        elif reason == 6:
            cert = create_certificate(x509.Name([]), ca_cert.subject, ca_key, key.public_key())

        save_key_cert(key, cert,
                      os.path.join(INVALID_DIR, f"invalid_ecu_{i:03}_key.pem"),
                      os.path.join(INVALID_DIR, f"invalid_ecu_{i:03}.pem"))
    except Exception as e:
        print(f"Failed to generate invalid_ecu_{i:03}: {e}")

# --- Feature Extraction ---
with open(os.path.join(BASE_DIR, "ca_cert.pem"), "rb") as f:
    ca_cert = x509.load_pem_x509_certificate(f.read())
    ca_subject = ca_cert.subject
    ca_public_key = ca_cert.public_key()

def extract_features(cert_path, seen_serials):
    print(f"\n Verifying Certificate: {cert_path}")
    features = np.zeros(6)
    try:
        with open(cert_path, "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())

        now = datetime.now(timezone.utc)

        features[0] = int(cert.issuer == ca_subject)
        print(f"   - Issuer match: {bool(features[0])}")

        features[1] = int(cert.serial_number != 0 and cert.serial_number not in seen_serials)
        print(f"   - Unique serial: {bool(features[1])}")
        seen_serials.add(cert.serial_number)

        features[2] = int(cert.not_valid_before_utc <= now <= cert.not_valid_after_utc)
        print(f"   - Date valid: {bool(features[2])}")

        try:
            bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
            features[3] = int(not bc.ca)
            print(f"   - Basic Constraints (not CA): {bool(features[3])}")
        except x509.ExtensionNotFound:
            features[3] = 0
            print("   - Basic Constraints missing")

        features[4] = int(len(cert.subject) > 0)
        print(f"   - Has subject: {bool(features[4])}")

        try:
            ca_public_key.verify(
                signature=cert.signature,
                data=cert.tbs_certificate_bytes,
                padding=padding.PKCS1v15(),
                algorithm=cert.signature_hash_algorithm,
            )
            features[5] = 1
            print("   - Signature valid")
        except Exception:
            features[5] = 0
            print("   - Signature invalid")

    except Exception as e:
        print(f" Error reading certificate: {e}")
    return features

# --- Dataset Creation ---
X, y = [], []
seen_serials = set()

def is_certificate_file(filename):
    return filename.endswith(".pem") and "key" not in filename and filename != "ca_cert.pem"

for label, folder in [(1, VALID_DIR), (0, INVALID_DIR)]:
    for fname in os.listdir(folder):
        if is_certificate_file(fname):
            path = os.path.join(folder, fname)
            X.append(extract_features(path, seen_serials))
            y.append(label)

X = np.array(X)
y = np.array(y)

# --- Train/Test Split ---
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# --- Train Classifier ---
model = SGDClassifier(loss="hinge", max_iter=1, tol=None, learning_rate="optimal", warm_start=True, random_state=42)
EPOCHS = 50
train_accuracies, val_accuracies, train_losses, val_losses = [], [], [], []
classes = np.unique(y_train)

def scaled_probs(scores):
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    return np.clip(scores, 1e-10, 1 - 1e-10)

for epoch in range(EPOCHS):
    model.partial_fit(X_train, y_train, classes=classes)
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_train_score = model.decision_function(X_train)
    y_val_score = model.decision_function(X_val)

    train_accuracies.append(accuracy_score(y_train, y_train_pred))
    val_accuracies.append(accuracy_score(y_val, y_val_pred))
    train_losses.append(log_loss(y_train, scaled_probs(y_train_score)))
    val_losses.append(log_loss(y_val, scaled_probs(y_val_score)))

    print(f"Epoch {epoch+1}/{EPOCHS} - Train Acc: {train_accuracies[-1]:.3f}, Val Acc: {val_accuracies[-1]:.3f}")

# --- Final Test Accuracy ---
test_acc = accuracy_score(y_test, model.predict(X_test))
print(f"\n Final Test Accuracy: {test_acc*100:.2f}%")

# --- Plot Accuracy and Loss ---
plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
epochs_exp = [2**i for i in range(int(np.log2(EPOCHS)) + 1)]
train_acc_exp = [train_accuracies[min(e - 1, EPOCHS - 1)] for e in epochs_exp]
val_acc_exp = [val_accuracies[min(e - 1, EPOCHS - 1)] for e in epochs_exp]
plt.plot(epochs_exp, train_acc_exp, label="Train Acc")
plt.plot(epochs_exp, val_acc_exp, label="Val Acc")
plt.xscale("linear")
plt.title("Accuracy over Epochs (Exponential X-Axis)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(range(1, EPOCHS + 1), train_losses, label="Train Loss")
plt.plot(range(1, EPOCHS + 1), val_losses, label="Val Loss")
plt.title("Log Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Log Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# --- Confusion Matrix and Report ---
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Invalid", "Valid"])

print("\n Confusion Matrix:")
print(cm)

plt.figure(figsize=(6, 6))
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title("Confusion Matrix")
plt.grid(False)
plt.show()

print("\n Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Invalid", "Valid"]))

# --- Manual Certificate Classification ---
def classify_certificate(cert_path, model, seen_serials):
    print("\n" + "="*60)
    print(f" MANUAL VERIFICATION: {cert_path}")
    print("="*60)
    features = extract_features(cert_path, seen_serials.copy())
    prediction = model.predict([features])[0]
    label = "VALID ✅" if prediction == 1 else "INVALID ❌"
    print("\n FINAL RESULT: Certificate classified as", label)
    print("="*60 + "\n")

# Example manual path
manual_path = "certs/invalid/invalid_ecu_001.pem"
classify_certificate(manual_path, model, seen_serials)

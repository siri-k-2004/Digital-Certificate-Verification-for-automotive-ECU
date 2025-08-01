import os
from datetime import datetime, timezone
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding

CERT_DIR = "certs"
CA_CERT_PATH = os.path.join(CERT_DIR, "ca_cert.pem")

# Load CA cert
with open(CA_CERT_PATH, "rb") as f:
    ca_cert = x509.load_pem_x509_certificate(f.read())
    ca_subject = ca_cert.subject
    ca_public_key = ca_cert.public_key()

# Keep track of serial numbers to detect duplicates
seen_serial_numbers = set()

def is_certificate_file(filename):
    return filename.endswith(".pem") and "key" not in filename and filename != "ca_cert.pem"

def verify_certificate(cert_path):
    try:
        with open(cert_path, "rb") as f:
            cert_data = f.read()
        cert = x509.load_pem_x509_certificate(cert_data)

        # Empty subject
        if len(cert.subject) == 0:
            return False, "Empty subject name"

        # Issuer must match CA
        if cert.issuer != ca_subject:
            return False, "Issuer mismatch (not signed by our CA)"

        # Weak signature algorithm (SHA1 or less)
        if isinstance(cert.signature_hash_algorithm, hashes.SHA1):
            return False, "Weak signature algorithm (SHA1 not allowed)"

        # Serial number = 0 check
        if cert.serial_number == 0:
            return False, "Invalid serial number (0)"

        # Duplicate serial number
        if cert.serial_number in seen_serial_numbers:
            return False, "Duplicate serial number"
        seen_serial_numbers.add(cert.serial_number)

        # Signature verification
        try:
            ca_public_key.verify(
                signature=cert.signature,
                data=cert.tbs_certificate_bytes,
                padding=padding.PKCS1v15(),
                algorithm=cert.signature_hash_algorithm,
            )
        except Exception:
            return False, "Signature verification failed"

        # Validity window
        now = datetime.now(timezone.utc)
        if cert.not_valid_before_utc > now:
            return False, "Certificate not yet valid"
        if cert.not_valid_after_utc < now:
            return False, "Certificate expired"

        # BasicConstraints check
        try:
            bc = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
            if bc.ca:
                return False, "Certificate is marked as CA but should be end-entity"
        except x509.ExtensionNotFound:
            return False, "Missing BasicConstraints extension"

        return True, "Valid: Signature, Issuer, Dates, Extensions OK"

    except Exception as e:
        return False, f"Load or parse failed: {e}"

# Run verification
print("🔍 Verifying ECU Certificates:\n")

for category in ["valid", "invalid"]:
    folder = os.path.join(CERT_DIR, category)
    print(f"\n📁 {category.upper()} CERTIFICATES")
    for filename in sorted(os.listdir(folder)):
        if not is_certificate_file(filename):
            continue
        cert_path = os.path.join(folder, filename)
        is_valid, reason = verify_certificate(cert_path)
        status = "✅ VALID" if is_valid else f"❌ INVALID ({reason})"
        print(f"{filename:35} → {status}")

"""Cryptographic utilities for secure communication and data integrity.

Provides:
- AES-GCM authenticated encryption for score submissions
- HMAC-based message authentication
- Key derivation via HKDF
- Digital signature generation and verification via Ed25519

Uses the ``cryptography`` library for all primitives.
"""

from __future__ import annotations

import os

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.hmac import HMAC


class AESCipher:
    """AES-256-GCM authenticated encryption.

    Provides confidentiality and integrity for score data transmitted
    between federation participants and the server.

    Example::

        cipher = AESCipher.generate()
        ciphertext, nonce = cipher.encrypt(b"sensitive data")
        plaintext = cipher.decrypt(ciphertext, nonce)
    """

    NONCE_SIZE = 12  # 96 bits, recommended for AES-GCM
    KEY_SIZE = 32  # 256 bits

    def __init__(self, key: bytes) -> None:
        if len(key) != self.KEY_SIZE:
            raise ValueError(f"Key must be {self.KEY_SIZE} bytes, got {len(key)}")
        self._aesgcm = AESGCM(key)
        self._key = key

    @classmethod
    def generate(cls) -> AESCipher:
        """Generate a new AES cipher with a random key.

        Returns:
            A new ``AESCipher`` instance.
        """
        key = AESGCM.generate_key(bit_length=256)
        return cls(key)

    @classmethod
    def from_key(cls, key: bytes) -> AESCipher:
        """Create a cipher from an existing key.

        Args:
            key: 32-byte AES key.

        Returns:
            An ``AESCipher`` instance.
        """
        return cls(key)

    def encrypt(
        self,
        plaintext: bytes,
        associated_data: bytes | None = None,
    ) -> tuple[bytes, bytes]:
        """Encrypt data with AES-256-GCM.

        Args:
            plaintext: Data to encrypt.
            associated_data: Optional additional authenticated data (AAD).

        Returns:
            Tuple of (ciphertext, nonce).
        """
        nonce = os.urandom(self.NONCE_SIZE)
        ciphertext = self._aesgcm.encrypt(nonce, plaintext, associated_data)
        return ciphertext, nonce

    def decrypt(
        self,
        ciphertext: bytes,
        nonce: bytes,
        associated_data: bytes | None = None,
    ) -> bytes:
        """Decrypt AES-256-GCM ciphertext.

        Args:
            ciphertext: Encrypted data (includes GCM tag).
            nonce: The nonce used during encryption.
            associated_data: AAD used during encryption (must match).

        Returns:
            Decrypted plaintext.

        Raises:
            cryptography.exceptions.InvalidTag: If authentication fails.
        """
        return self._aesgcm.decrypt(nonce, ciphertext, associated_data)

    @property
    def key(self) -> bytes:
        """Return the raw key bytes."""
        return self._key


def derive_key(
    master_key: bytes,
    info: bytes,
    length: int = 32,
    salt: bytes | None = None,
) -> bytes:
    """Derive a cryptographic key using HKDF-SHA256.

    HKDF (HMAC-based Key Derivation Function) as defined in RFC 5869.

    Args:
        master_key: Input keying material.
        info: Context-specific info string.
        length: Desired output key length in bytes.
        salt: Optional salt (random value recommended).

    Returns:
        Derived key bytes.
    """
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=salt,
        info=info,
    )
    return hkdf.derive(master_key)


def compute_hmac(key: bytes, data: bytes) -> bytes:
    """Compute HMAC-SHA256 of data.

    Args:
        key: HMAC key.
        data: Data to authenticate.

    Returns:
        HMAC digest bytes.
    """
    h = HMAC(key, hashes.SHA256())
    h.update(data)
    return h.finalize()


def verify_hmac(key: bytes, data: bytes, signature: bytes) -> bool:
    """Verify an HMAC-SHA256 signature.

    Args:
        key: HMAC key.
        data: Original data.
        signature: HMAC to verify.

    Returns:
        True if valid, False otherwise.
    """
    h = HMAC(key, hashes.SHA256())
    h.update(data)
    try:
        h.verify(signature)
        return True
    except Exception:
        return False


class Ed25519Signer:
    """Ed25519 digital signature for participant authentication.

    Example::

        signer = Ed25519Signer.generate()
        signature = signer.sign(b"message")
        assert signer.verify(b"message", signature)

        # Share the public key
        pub_bytes = signer.public_key_bytes()
    """

    def __init__(self, private_key: Ed25519PrivateKey) -> None:
        self._private_key = private_key
        self._public_key = private_key.public_key()

    @classmethod
    def generate(cls) -> Ed25519Signer:
        """Generate a new Ed25519 key pair.

        Returns:
            A new ``Ed25519Signer``.
        """
        private_key = Ed25519PrivateKey.generate()
        return cls(private_key)

    def sign(self, data: bytes) -> bytes:
        """Sign data with the private key.

        Args:
            data: Data to sign.

        Returns:
            64-byte Ed25519 signature.
        """
        return self._private_key.sign(data)

    def verify(self, data: bytes, signature: bytes) -> bool:
        """Verify a signature against the public key.

        Args:
            data: Original data.
            signature: Signature to verify.

        Returns:
            True if the signature is valid.
        """
        try:
            self._public_key.verify(signature, data)
            return True
        except Exception:
            return False

    def public_key_bytes(self) -> bytes:
        """Export the public key as raw bytes.

        Returns:
            32-byte Ed25519 public key.
        """
        return self._public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    @staticmethod
    def verify_with_public_key(
        public_key_bytes: bytes,
        data: bytes,
        signature: bytes,
    ) -> bool:
        """Verify a signature using a raw public key.

        Args:
            public_key_bytes: 32-byte Ed25519 public key.
            data: Original data.
            signature: Signature to verify.

        Returns:
            True if valid.
        """
        try:
            public_key = Ed25519PublicKey.from_public_bytes(public_key_bytes)
            public_key.verify(signature, data)
            return True
        except Exception:
            return False

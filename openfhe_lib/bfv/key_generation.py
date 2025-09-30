import os
import sys
from openfhe import (
    CCParamsBFVRNS,
    GenCryptoContext,
    PKESchemeFeature,
    SerializeToFile,
    ClearEvalMultKeys,
    ReleaseAllContexts,
    BINARY,
)


class OpenFHEKeygen:
    def __init__(
        self,
        data_folder="cryptocontext/bfv",
        cc_filename="crypto_context.txt",
        pubkey_filename="public_key.txt",
        prikey_filename="private_key.txt",
        multkey_filename="mult_key.txt",
        mult_depth=8,
        scale_mod_size=40,
        batch_size=8192 * 2,
        serial_type=BINARY,
    ):
        self.DATAFOLDER_PYTHON = data_folder
        self.CC_LOCATION = cc_filename
        self.PUBKEY_LOCATION = pubkey_filename
        self.PRIKEY_LOCATION = prikey_filename
        self.MULTKEY_LOCATION = multkey_filename
        self.MULT_DEPTH = mult_depth
        self.SCALE_MOD_SIZE = scale_mod_size
        self.BATCH_SIZE = batch_size
        self.SERIAL_TYPE = serial_type

        self.crypto_context = None
        self.key_pair = None

    def set_bfv_context(self):
        batchSize = 16
        print("1. Setting up BFV crypto parameters...")
        parameters = CCParamsBFVRNS()
        parameters.SetPlaintextModulus(65537)
        parameters.SetBatchSize(batchSize)
        parameters.SetMultiplicativeDepth(2)
        parameters.SetRingDim(self.BATCH_SIZE)

        print("2. Generating BFV crypto context...")
        crypto_context = GenCryptoContext(parameters)

        print("3. Enabling features...")
        crypto_context.Enable(PKESchemeFeature.PKE)
        crypto_context.Enable(PKESchemeFeature.KEYSWITCH)
        crypto_context.Enable(PKESchemeFeature.LEVELEDSHE)
        crypto_context.Enable(PKESchemeFeature.ADVANCEDSHE)
        crypto_context.Enable(PKESchemeFeature.MULTIPARTY)

        print("   BFV crypto context initialized successfully.")
        self.crypto_context = crypto_context

    def save_serialized_object(self, obj, filepath, obj_name):
        if not SerializeToFile(filepath, obj, self.SERIAL_TYPE):
            print(
                f"Error: Could not serialize {obj_name} to {filepath}", file=sys.stderr
            )
            sys.exit(1)
        print(f"   Successfully saved {obj_name} to: {filepath}")

    def save_crypto_context(self):
        cc_file = os.path.join(self.DATAFOLDER_PYTHON, self.CC_LOCATION)
        self.save_serialized_object(self.crypto_context, cc_file, "CryptoContext")

    def save_public_key(self):
        pubkey_file = os.path.join(self.DATAFOLDER_PYTHON, self.PUBKEY_LOCATION)
        self.save_serialized_object(self.key_pair.publicKey, pubkey_file, "Public Key")

    def save_private_key(self):
        prikey_file = os.path.join(self.DATAFOLDER_PYTHON, self.PRIKEY_LOCATION)
        self.save_serialized_object(self.key_pair.secretKey, prikey_file, "Private Key")

    def save_mult_key(self):
        multkey_file = os.path.join(self.DATAFOLDER_PYTHON, self.MULTKEY_LOCATION)
        if not self.crypto_context.SerializeEvalMultKey(multkey_file, self.SERIAL_TYPE):
            print(
                f"Error: Could not serialize Multiplication Key to {multkey_file}",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"   Successfully saved Multiplication Key to: {multkey_file}")

    def generate_keys(self):
        print("4. Generating key pair (public/private)...")
        self.key_pair = self.crypto_context.KeyGen()
        if not self.key_pair.good():
            print("Error: Key generation failed!", file=sys.stderr)
            sys.exit(1)
        print("   Key pair generated successfully.")

        print("5. Generating multiplication (relinearization) keys...")
        self.crypto_context.EvalMultKeyGen(self.key_pair.secretKey)
        print("   Multiplication keys generated successfully.")

    def run(self):
        print("--- OpenFHE Python Key Generation and Serialization ---")

        if not os.path.exists(self.DATAFOLDER_PYTHON):
            try:
                os.makedirs(self.DATAFOLDER_PYTHON)
                print(f"Created output directory: {self.DATAFOLDER_PYTHON}")
            except OSError as e:
                print(
                    f"Error creating directory {self.DATAFOLDER_PYTHON}: {e}",
                    file=sys.stderr,
                )
                sys.exit(1)

        self.set_bfv_context()
        self.generate_keys()

        print("6. Serializing and saving keys and context...")
        self.save_crypto_context()
        self.save_public_key()
        self.save_private_key()
        self.save_mult_key()

        print("\n--- All operations completed successfully. ---")
        print(f"Serialized data saved in: {os.path.abspath(self.DATAFOLDER_PYTHON)}")

        ClearEvalMultKeys()
        self.crypto_context.ClearEvalAutomorphismKeys()
        ReleaseAllContexts()

        return 0


if __name__ == "__main__":
    sys.exit(OpenFHEKeygen().run())
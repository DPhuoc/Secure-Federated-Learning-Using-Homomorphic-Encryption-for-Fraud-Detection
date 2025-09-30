import grpc
from concurrent import futures
import threading
import fhe_pb2, fhe_pb2_grpc
from openfhe import DeserializeCryptoContextString, DeserializeCiphertextString, Serialize, BINARY, JSON, SCHEME, DeserializePublicKeyString

REQUIRED_CLIENTS = 3

class FheCoordinatorServicer(fhe_pb2_grpc.FheCoordinatorServicer):
    def __init__(self):
        self.clients = {}
        self.ciphertexts = {}
        self.lock = threading.Lock()
        self.cc = None
        self.first_client_key = None
        self.scheme_id = None

    def RegisterClient(self, request, context):
        with self.lock:
            print(f"[Server] {request.client_id} registers")
            if not self.cc:
                self.cc = DeserializeCryptoContextString(request.crypto_context, BINARY)
                self.first_client_key = DeserializePublicKeyString(request.public_key, BINARY)
                self.scheme_id = request.scheme

            self.clients[request.client_id] = request.public_key
            ready = len(self.clients) >= REQUIRED_CLIENTS
            print(f"[Server] Waiting for {REQUIRED_CLIENTS - len(self.clients)} more clients...")
            return fhe_pb2.JoinResponse(ready=ready)

    def SubmitCiphertext(self, request, context):
        with self.lock:
            print(f"[Server] received ciphertext from {request.sender_id}")
            ct = DeserializeCiphertextString(request.ciphertext, JSON)
            self.ciphertexts[request.sender_id] = ct

            # Wait until we have all required clients' data
            if len(self.ciphertexts) < REQUIRED_CLIENTS:
                print(f"[Server] Waiting for {REQUIRED_CLIENTS - len(self.ciphertexts)} more ciphertexts...")
                # Return the same ciphertext until we have enough clients
                return fhe_pb2.CiphertextMessage(
                    sender_id="server",
                    crypto_context=request.crypto_context,
                    ciphertext=request.ciphertext
                )

            # Calculate average only when we have all required clients
            sum_ct = None
            for ct in self.ciphertexts.values():
                if sum_ct is None:
                    sum_ct = ct
                else:
                    sum_ct = self.cc.EvalAdd(sum_ct, ct)

            # Divide by number of clients to get average
            if self.scheme_id == "CKKS":
                avg_ct = self.cc.EvalMult(sum_ct, 1.0 / REQUIRED_CLIENTS)
            else:
                print(self.scheme_id)
                avg_ct = sum_ct

            
            result_cipher = Serialize(avg_ct, JSON)
            print(f"[Server] Calculated average from {len(self.ciphertexts)} clients")
            return fhe_pb2.CiphertextMessage(
                sender_id="server",
                crypto_context=request.crypto_context,
                ciphertext=result_cipher
            )

def serve():
    with open('/home/ADP/NT219.P21.ANTN/cert/certificate.crt', 'rb') as f:
        server_cert = f.read()
    with open('/home/ADP/NT219.P21.ANTN/cert/private.key', 'rb') as f:
        server_key = f.read()
    server_credentials = grpc.ssl_server_credentials(((server_key, server_cert),))
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=10),
        options=[
            ('grpc.max_send_message_length', 100 * 1024 * 1024),
            ('grpc.max_receive_message_length', 100 * 1024 * 1024),
            ('grpc.max_metadata_size', 100 * 1024 * 1024)
        ]
    )
    fhe_pb2_grpc.add_FheCoordinatorServicer_to_server(FheCoordinatorServicer(), server)
    server.add_secure_port('[::]:50051', server_credentials)
    server.start()
    print(f"[Server] started on port 50051 with TLS, waiting for {REQUIRED_CLIENTS} clients...")
    server.wait_for_termination()

if __name__ == '__main__':
    serve()

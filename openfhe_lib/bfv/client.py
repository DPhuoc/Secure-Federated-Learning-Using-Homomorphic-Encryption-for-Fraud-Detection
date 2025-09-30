import grpc, sys, time, os
from concurrent import futures
from openfhe import (
    BINARY,
    JSON,
    Serialize,
    DeserializeCiphertextString,
    DeserializeCryptoContext,
    DeserializePublicKey,
    DeserializePrivateKey,
    SerializeToFile
)
from .. import fhe_pb2, fhe_pb2_grpc
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from model.BinaryClassifier import BinaryClassifier, FraudDataset
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

DATA_FOLDER = "cryptocontext/bfv"
CC_FILE = os.path.join(DATA_FOLDER, "crypto_context.txt")
PUBKEY_FILE = os.path.join(DATA_FOLDER, "public_key.txt")
PRIKEY_FILE = os.path.join(DATA_FOLDER, "private_key.txt")
MULTKEY_FILE = os.path.join(DATA_FOLDER, "mult_key.txt")

def create_channel():
    credentials = grpc.ssl_channel_credentials()  # Uses system default CAs
    return grpc.secure_channel(
        'chatbotai.eastus2.cloudapp.azure.com:50051',
        credentials,
        options=[
            ('grpc.max_send_message_length', 100 * 1024 * 1024),
            ('grpc.max_receive_message_length', 100 * 1024 * 1024),
            ('grpc.max_metadata_size', 100 * 1024 * 1024)
        ]
    )

class Client:
    def __init__(self, client_id, data_train_url, data_test_url, n_features, iters):
        self.id = client_id
        cc_obj, res_cc = DeserializeCryptoContext(CC_FILE, BINARY)
        if not res_cc:
            print(f"Error: Cannot load CryptoContext from {CC_FILE}", file=sys.stderr)
            return False
        self.cc = cc_obj

        pubkey_obj, res_pub = DeserializePublicKey(PUBKEY_FILE, BINARY)
        if not res_pub:
            print(f"Error: Cannot load Public Key from {PUBKEY_FILE}", file=sys.stderr)
            return False
        self.pub = pubkey_obj

        privkey_obj, res_pri = DeserializePrivateKey(PRIKEY_FILE, BINARY)
        if not res_pri:
            print(f"Error: Cannot load Private Key from {PRIKEY_FILE}", file=sys.stderr)
            return False
        self.sk = privkey_obj

        if not self.cc.DeserializeEvalMultKey(MULTKEY_FILE, BINARY):
            print(f"Error: Cannot load Multiplication Key from {MULTKEY_FILE}", file=sys.stderr)
            return False

        print(f"[{self.id}] Keys loaded successfully")

        self.BATCH_SIZE = 8192 * 2  # Same as in crypto params
        
        self.df_preprocessed = self.preprocess_data(data_train_url)
        self.t_df_preprocessed = self.preprocess_data(data_test_url)
        self.train_loader, self.test_loader = self.to_Fraud_Data()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.local_model = BinaryClassifier(n_features).to(self.device)
        
        self.to_percent = lambda x: '{:.2f}%'.format(x)
        self.num_epochs = iters
        self.accuracies = []
        self.losses = []
        self.shapes = []

    def preprocess_data(self, data_url):
        df = pd.read_csv(data_url)
        # Drop unnecessary columns
        df = df.drop(['cc_num', 'trans_date_trans_time', 'first', 'last', 'dob', 'street', 'trans_num', 'unix_time'], axis=1)

        # Handle outliers for 'amt' and 'city_pop'
        numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns
        for col in numerical_columns:
            if col in ['amt', 'city_pop']:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

        # Encode categorical variables
        label_encoder = LabelEncoder()
        categorical_columns = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_columns:
            df[col] = label_encoder.fit_transform(df[col])

        # Convert gender to binary
        df['gender'] = df['gender'].apply(lambda x: 1 if x == 'M' else 0)

        # Normalize numerical features
        scaler = MinMaxScaler()
        df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

        return df_scaled
    
    def to_Fraud_Data(self):
        X_train = self.df_preprocessed.drop('is_fraud', axis=1)
        y_train = self.df_preprocessed['is_fraud']
        X_test = self.t_df_preprocessed.drop('is_fraud', axis=1)
        y_test = self.t_df_preprocessed['is_fraud']

        X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

        X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

        train_dataset = FraudDataset(X_train_tensor, y_train_tensor)
        test_dataset = FraudDataset(X_test_tensor, y_test_tensor)

        train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=512, pin_memory=True)

        return train_loader, test_loader
    
    def evaluate_accuracy(self):
        self.local_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for features, labels in self.test_loader:
                features, labels = features.to(self.device), labels.to(self.device)
                outputs = self.local_model(features)
                predicted = torch.sigmoid(outputs)
                predicted = (predicted > 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        accuracy = correct / total
        print(f"[{self.id}] Accuracy: {accuracy:.4f}")
        return accuracy

    def local_training(self, debug=True):
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)

        for epoch in range(self.num_epochs):
            self.local_model.train()
            total_loss = 0
            for features, labels in self.train_loader:
                features, labels = features.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.local_model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(self.train_loader)
            print(f"Epoch [{epoch + 1}/{self.num_epochs}], Loss: {avg_loss:.4f}")

        #  Evaluation
        self.evaluate_accuracy()

    def model_parameters_to_flat_vector(self):
        SCALE = 10000 
        flat_vector = []
        self.shapes = []  # Reset shapes before collecting new ones

        param_file = f"openfhe_lib/bfv/{self.id}_params.txt"
        for name, param in self.local_model.named_parameters():
            tensor = param.data
            self.shapes.append(tensor.shape)
            float_vals = tensor.flatten().tolist()
            int_vals = [int(x * SCALE) for x in float_vals]  
            flat_vector.extend(int_vals)
            
        # only do it in development
        with open(param_file, 'w') as f:
            for val in flat_vector:
                f.write(f"{val}\n")

        # Pad the vector to match BATCH_SIZE if needed
        if len(flat_vector) < self.BATCH_SIZE:
            flat_vector.extend([0] * (self.BATCH_SIZE - len(flat_vector)))
        elif len(flat_vector) > self.BATCH_SIZE:
            print(f"Warning: Model parameters ({len(flat_vector)}) exceed BATCH_SIZE ({self.BATCH_SIZE})")
            flat_vector = flat_vector[:self.BATCH_SIZE]

        return flat_vector
    
    def flat_vector_to_parameter_tensors(self, flat_vector):
        tensors = []
        index = 0
        
        for shape in self.shapes:
            numel = torch.tensor([], dtype=torch.float).new_empty(shape).numel()
            tensor_values = flat_vector[index:index+numel]
            # Ensure float32 dtype here
            tensor = torch.tensor(tensor_values, dtype=torch.float32).view(shape)
            tensors.append(tensor)
            index += numel
        return tensors

    def register(self):
        stub = fhe_pb2_grpc.FheCoordinatorStub(create_channel())
        while True:
            resp = stub.RegisterClient(fhe_pb2.ClientJoinRequest(
                client_id=self.id,
                crypto_context=Serialize(self.cc, BINARY),
                public_key=Serialize(self.pub, BINARY),
                scheme="BFV"
            ))
            if resp.ready:
                print(f"[{self.id}] Server is ready with all required clients")
                break
            print(f"[{self.id}] Server not ready yet, waiting...")
            time.sleep(1)
        return resp

    def send_for_eval(self):
        stub = fhe_pb2_grpc.FheCoordinatorStub(create_channel())
        
        # Train local model first
        print(f"[{self.id}] Starting local training...")
        self.local_training()
        
        # Convert model parameters to vector
        data_vector = self.model_parameters_to_flat_vector()
        print(f"[{self.id}] Converting model parameters to encrypted form...")
        
        pt = self.cc.MakePackedPlaintext(data_vector)
        ct = self.cc.Encrypt(self.pub, pt)
        
        crypto_context_data = Serialize(self.cc, BINARY)
        ciphertext_data = Serialize(ct, JSON)
        
        SerializeToFile(f"openfhe_lib/bfv/enc_{self.id}_params.txt", ct, BINARY)
        
        firstTime = True

        while True:
            resp = stub.SubmitCiphertext(fhe_pb2.CiphertextMessage(
                sender_id=self.id,
                crypto_context=crypto_context_data,
                ciphertext=ciphertext_data
            ))
            
            SCALE = 10000

            ct_result = DeserializeCiphertextString(resp.ciphertext, JSON)
            pt_result = self.cc.Decrypt(self.sk, ct_result)
            pt_result.SetLength(self.BATCH_SIZE)
            decrypted_vector = pt_result.GetPackedValue()

            flat_params = [float(val / SCALE / 3) for val in decrypted_vector]
            
            if not firstTime:
                print(f"[{self.id}] Updating model with aggregated parameters...")
                tensors = self.flat_vector_to_parameter_tensors(flat_params)

                for (name, param), tensor in zip(self.local_model.named_parameters(), tensors):
                    param.data = tensor.to(self.device).clone()
                
                # Evaluate updated model
                print(f"[{self.id}] Evaluating updated model...")
                accuracy = self.evaluate_accuracy()
                self.accuracies.append(accuracy)
                return accuracy
            
            firstTime = False
            print(f"[{self.id}] waiting for other clients...")
            time.sleep(5)

if __name__ == '__main__':
    if not os.path.exists(CC_FILE):
        print("Error: Required key files not found in cryptocontext/")
        print("Please generate keys first using OpenFHEKeygen")
        sys.exit(1)
        
    if len(sys.argv) != 6:
        print("Usage: python client.py <client_id> <train_data> <test_data> <n_features> <iterations>")
        sys.exit(1)
        
    client = Client(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    resp = client.register()
    accuracy = client.send_for_eval()
    print(f"Final accuracy: {accuracy:.4f}")

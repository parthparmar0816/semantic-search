from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

class EmbeddingGenerator:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # load tokenizer + model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        # warm-up
        v = self.embed_query("test")
        self.dimension = len(v)

    def embed_query(self, text: str):
        if isinstance(text, str):
            texts = [text]
        else:
            texts = list(text)
        encoded = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.model(**encoded)
        # mean pooling over tokens (last_hidden_state)
        token_vecs = outputs.last_hidden_state  # (batch, seq_len, dim)
        attention_mask = encoded.get("attention_mask", None)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).expand(token_vecs.size()).float()
            sum_vec = torch.sum(token_vecs * mask, dim=1)
            summed_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_pooled = sum_vec / summed_mask
        else:
            mean_pooled = token_vecs.mean(dim=1)

        embeddings = mean_pooled.cpu().numpy().astype("float32")
        # normalize to unit length
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        embeddings = embeddings / norms
        if embeddings.shape[0] == 1:
            return embeddings[0]
        return embeddings
        

embedding_generator = EmbeddingGenerator()

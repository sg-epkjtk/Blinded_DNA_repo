#Code for Viral Dataset (tokendim=8)

# final virus dataset script
import math
import random
import time
import os
import csv
import zlib
import psutil
import statistics
from collections import Counter
from itertools import product
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import t
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, f1_score, accuracy_score, classification_report
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pynvml
from numba import njit, prange, set_num_threads
from tqdm import tqdm

# Set the number of threads for njit functions (maximum allowed value: 8)
set_num_threads(16)

# Training and model parameters
#TRAIN_PERCENT = 0.021
#DEV_PERCENT   = 0.07

TRAIN_PERCENT = 1
DEV_PERCENT = 1

NOISE_LEVEL = 0.00
BATCH_SIZE = 256
EPOCHS = 200
LEARNING_RATE = 39e-5
NUM_CLASSES = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n = 1  
chunk_length = 22
MODEL_DROPOUT = 0.15
c_percent = 100

# Parameters specific to precomputed augmentations:
NUM_CANDIDATES = 300
OFFSET_RATIO = 0.5
ALPHA = 5.7
BETA = 0.3

# Number of threads used for Kolmogorov-based compression
NUM_KOLMOGOROV_THREADS = 16

# =============================================================================
# Configurazione e varianti di modello
# =============================================================================
group_config = {
    "label": "TOKEN_DIM=256, SEQ_LEN=256",
    "TOKEN_DIM": 8,
    "SEQ_LEN": 256,
    "aug_mode": None
}

# =============================================================================
# Functions for dataset loading, noise injection, and conversion
# =============================================================================
def load_csv_as_df(filename):
    df = pd.read_csv(filename)
    df = df.rename(columns={'Type': 'label', 'Sequence': 'sequence'})
    if 'label' in df.columns:
        df['label'] = df['label'].apply(lambda x: int(x.replace("Class", "")) - 1)
    return df

def add_noise_to_sequence(seq, noise_level=NOISE_LEVEL):
    nucleotides = ['A', 'C', 'G', 'T']
    return ''.join(random.choice(nucleotides) if random.random() < noise_level else c for c in seq)

PAD_ID = 4
NUC_MAP = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': PAD_ID}
vocab_size = PAD_ID + 1

def seqstring_to_intarray(seq):
    arr = np.empty(len(seq), dtype=np.int32)
    for i, ch in enumerate(seq):
        arr[i] = NUC_MAP.get(ch, 3)
    return arr

# =============================================================================
# Computation and loading of the global entropy distribution
# =============================================================================
def get_alphabet(n):
    return [''.join(p) for p in product("ACGT", repeat=n)]

@lru_cache(maxsize=None)
def get_partitions_cached(total, max_value):
    if total == 0:
        return ((),)
    result = []
    for i in range(min(total, max_value), 0, -1):
        for tail in get_partitions_cached(total - i, i):
            result.append((i,) + tail)
    return tuple(result)

@lru_cache(maxsize=None)
def find_partitions(total, max_length):
    all_parts = get_partitions_cached(total, total)
    return tuple(p for p in all_parts if len(p) <= max_length)

@lru_cache(maxsize=None)
def count_sequences_cached(partition, l, n):
    alphabet = list("ACGT") if n == 1 else get_alphabet(n)
    A = len(alphabet)
    k = len(partition)
    freq = Counter(partition)
    symmetry_factor = 1
    for v in freq.values():
        if v > 1:
            symmetry_factor *= math.factorial(v)
    part_factor = math.factorial(l) // math.prod(math.factorial(x) for x in partition)
    letter_factor = math.factorial(A) // math.factorial(A - k)
    total_sequences = letter_factor * part_factor
    return total_sequences // symmetry_factor

@lru_cache(maxsize=None)
def calculate_shannon_entropy_cached(partition):
    total = sum(partition)
    probabilities = [x / total for x in partition]
    return -sum(p * math.log2(p) for p in probabilities if p > 0)

def compute_global_distribution(chunk_length, n):
    l = chunk_length // n
    alphabet = list("ACGT") if n == 1 else get_alphabet(n)
    max_partition_length = len(alphabet)
    aggregated = Counter()
    partitions = find_partitions(l, max_partition_length)
    for part in tqdm(partitions, desc="Computing global distribution", unit="partition"):
        cnt = count_sequences_cached(part, l, n)
        ent = calculate_shannon_entropy_cached(part)
        aggregated[ent] += cnt
    return sorted(aggregated.items(), key=lambda x: x[0])

def load_or_compute_distribution(n, chunk_length, tag="full"):
    filename = f"entropy_distribution_chunk{chunk_length}n{n}{tag}.csv"
    if os.path.exists(filename):
        print(f"\n>> Loading global distribution from {filename}")
        distribution = []
        with open(filename, "r", newline="") as csvfile:
            reader = csv.reader(csvfile)
            next(reader)  # skip header
            for row in reader:
                distribution.append((float(row[0]), int(row[1])))
        distribution = sorted(distribution, key=lambda x: x[0])
    else:
        print("\n>> Global distribution file not found. Computing global distribution over full space...")
        distribution = compute_global_distribution(chunk_length, n)
        with open(filename, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["entropy", "count"])
            for ent, cnt in distribution:
                writer.writerow([ent, cnt])
        print(f">> Global distribution saved to {filename}")
    return distribution

# =============================================================================
# Functions to compute entropy (Python and Numba)
# =============================================================================
def compute_n_gram_entropy(seq, n):
    from collections import Counter
    s = seq.replace(" ", "").upper()
    if len(s) < n:
        return 0.0
    ngrams = [s[i:i+n] for i in range(len(s)-n+1)]
    counts = Counter(ngrams)
    total = sum(counts.values())
    return -sum((cnt/total) * math.log2(cnt/total) for cnt in counts.values() if cnt > 0)

@njit
def compute_n_gram_entropy_jit(arr, n):
    L = arr.shape[0]
    M = L // n  # numero di n-grammi non sovrapposti
    if M == 0:
        return 0.0
    freq = np.zeros(4**n, dtype=np.int32)
    for i in range(M):
        idx = 0
        start = i * n
        for j in range(n):
            idx = idx * 4 + arr[start + j]
        freq[idx] += 1
    total_ngrams = M
    ent = 0.0
    for i in range(freq.shape[0]):
        c = freq[i]
        if c > 0:
            p = c / total_ngrams
            ent -= p * np.log2(p)
    return ent

def count_occurrences(entropy_value, distribution):
    return sum(cnt for ent, cnt in distribution if ent <= entropy_value)

@njit
def count_occurrences_jit(entropy_value, entropies_array, counts_array):
    total = 0.0
    M = entropies_array.shape[0]
    for i in range(M):
        if entropies_array[i] <= entropy_value:
            total += counts_array[i]
        else:
            break
    return total

@njit
def calculate_ratio_jit(arr, n, entropies_array, counts_array, chunk_length):
    e = compute_n_gram_entropy_jit(arr, n)
    less_or_equal = count_occurrences_jit(e, entropies_array, counts_array)
    return less_or_equal / 4.00**chunk_length

# =============================================================================
# Cropping functions (random, ratio-based, entropy-based, etc.)
# =============================================================================
@njit(parallel=True)
def improved_random_crop_jit(arr, target_len, offset_ratio=OFFSET_RATIO):
    L = arr.shape[0]
    if L <= target_len:
        return arr
    center = (L - target_len) // 2
    max_offset = int((L - target_len) * offset_ratio)
    off = np.random.randint(-max_offset, max_offset + 1)
    start = center + off
    if start < 0:
        start = 0
    elif start > L - target_len:
        start = L - target_len
    return arr[start:start + target_len]

@njit(parallel=True)
def improved_ratio_based_crop_jit(
    arr,
    target_len,
    ratio_whole_seq,
    entropies_array,
    counts_array,
    n,
    chunk_length,
    num_candidates=NUM_CANDIDATES,
    offset_ratio=OFFSET_RATIO,
    alpha=ALPHA,
    beta=BETA
):
    L = arr.shape[0]
    if L <= target_len:
        return arr
    center = (L - target_len) // 2
    max_offset = int((L - target_len) * offset_ratio)
    offsets = np.empty(num_candidates, dtype=np.int32)
    for i in prange(num_candidates):
        offsets[i] = np.random.randint(-max_offset, max_offset + 1)
    scores = np.empty(num_candidates, dtype=np.float64)
    starts = np.empty(num_candidates, dtype=np.int32)
    for i in prange(num_candidates):
        off = offsets[i]
        start = center + off
        if start < 0:
            start = 0
        elif start > L - target_len:
            start = L - target_len
        starts[i] = start
        chunk = arr[start:start + target_len]
        cand_ratio = calculate_ratio_jit(chunk, n, entropies_array, counts_array, chunk_length)
        ratio_diff = abs(cand_ratio - ratio_whole_seq)
        offset_penalty = abs(off) / max_offset if max_offset > 0 else 0.0
        scores[i] = alpha * ratio_diff + beta * offset_penalty
    best_idx = 0
    best_score = scores[0]
    for i in range(1, num_candidates):
        if scores[i] < best_score:
            best_score = scores[i]
            best_idx = i
    best_start = starts[best_idx]
    return arr[best_start:best_start + target_len]

@njit(parallel=True)
def improved_entropy_based_crop_jit(
    arr,
    target_len,
    full_entropy,
    n,
    num_candidates=NUM_CANDIDATES,
    offset_ratio=OFFSET_RATIO,
    alpha=ALPHA,
    beta=BETA
):
    L = arr.shape[0]
    if L <= target_len:
        return arr
    center = (L - target_len) // 2
    max_offset = int((L - target_len) * offset_ratio)
    offsets = np.empty(num_candidates, dtype=np.int32)
    for i in prange(num_candidates):
        offsets[i] = np.random.randint(-max_offset, max_offset + 1)
    scores = np.empty(num_candidates, dtype=np.float64)
    starts = np.empty(num_candidates, dtype=np.int32)
    for i in prange(num_candidates):
        off = offsets[i]
        start = center + off
        if start < 0:
            start = 0
        elif start > L - target_len:
            start = L - target_len
        starts[i] = start
        chunk = arr[start:start + target_len]
        cand_ent = compute_n_gram_entropy_jit(chunk, n)
        ent_diff = abs(cand_ent - full_entropy)
        offset_penalty = abs(off) / max_offset if max_offset > 0 else 0.0
        scores[i] = alpha * ent_diff + beta * offset_penalty
    best_idx   = 0
    best_score = scores[0]
    for i in range(1, num_candidates):
        if scores[i] < best_score:
            best_score = scores[i]
            best_idx = i
    best_start = starts[best_idx]
    return arr[best_start:best_start + target_len]

@njit(parallel=True)
def shuffle_based_crop(arr, target_len, offset_ratio=OFFSET_RATIO):
    cropped = improved_random_crop_jit(arr, target_len, offset_ratio=offset_ratio)
    cropped = cropped.copy()
    np.random.shuffle(cropped)
    return cropped

# =============================================================================
# Kolmogorov-based compression with parallelization and caching (dynamic computation)
# =============================================================================
_KOLMOGOROV_CACHE = {}
_KOLMOGOROV_CACHE_MAX_SIZE = 300_000

def _compress_subchunk(args):
    chunk, pick = args
    if chunk.size == 0:
        return (0, chunk)
    seq_str = ",".join(str(x) for x in chunk)
    cached_val = _KOLMOGOROV_CACHE.get(seq_str, None)
    if cached_val is not None:
        return (cached_val, chunk)
    comp = zlib.compress(seq_str.encode("utf-8"), level=1)
    length = len(comp)
    if len(_KOLMOGOROV_CACHE) < _KOLMOGOROV_CACHE_MAX_SIZE:
        _KOLMOGOROV_CACHE[seq_str] = length
    return (length, chunk)

def kolmogorov_based_crop(
    arr,
    target_len,
    offset_ratio=OFFSET_RATIO,
    pick='max',
    num_candidates=NUM_CANDIDATES
):
    L = arr.shape[0]
    if L <= target_len:
        return arr
    center = (L - target_len) // 2
    max_offset = int((L - target_len) * offset_ratio)
    tasks = []
    for _ in range(num_candidates):
        off = random.randint(-max_offset, max_offset)
        start = center + off
        if start < 0:
            start = 0
        elif start > L - target_len:
            start = L - target_len
        chunk = arr[start:start + target_len]
        tasks.append((chunk, pick))
    best_chunk = None
    if pick == 'max':
        best_value = -math.inf
    else:
        best_value = math.inf
    with ThreadPoolExecutor(max_workers=NUM_KOLMOGOROV_THREADS) as executor:
        for comp_len, chunk in executor.map(_compress_subchunk, tasks):
            if pick == 'max':
                if comp_len > best_value:
                    best_value = comp_len
                    best_chunk = chunk
            else:
                if comp_len < best_value:
                    best_value = comp_len
                    best_chunk = chunk
    return best_chunk if best_chunk is not None else arr

# =============================================================================
# Dataset with precomputed augmentation (updated version)
# =============================================================================
class SequenceDataset(Dataset):
    def __init__(self, seqs_int_arrays, labels_list, max_len, entropies_array, counts_array, aug_mode='classic', precompute_aug=True):
        self.seqs_int_arrays = seqs_int_arrays
        self.labels = torch.tensor(labels_list, dtype=torch.long) if labels_list is not None else torch.zeros(len(seqs_int_arrays), dtype=torch.long)
        self.max_len = max_len
        self.aug_mode = aug_mode
        self.entropies_array = entropies_array
        self.counts_array = counts_array

        if precompute_aug:
            print(f"Precomputing augmentation for all sequences in mode '{aug_mode}'...")
            self.precomputed_aug = []
            self.precomputed_ratio = []
            for arr in tqdm(self.seqs_int_arrays, desc="Precomputing augmentation", unit="seq"):
                # Compute the ratio over the entire sequence (useful for 'r_based')
                ratio_val = calculate_ratio_jit(arr, n, self.entropies_array, self.counts_array, chunk_length)
                self.precomputed_ratio.append(ratio_val)
                if self.aug_mode == 'classic':  # Random crop
                    aug_arr = improved_random_crop_jit(arr, self.max_len, offset_ratio=OFFSET_RATIO)
                elif self.aug_mode == 'kolmogorov':
                    aug_arr = kolmogorov_based_crop(arr, self.max_len, offset_ratio=OFFSET_RATIO, pick='max', num_candidates=NUM_CANDIDATES)
                elif self.aug_mode == 'none':
                    if arr.shape[0] > self.max_len:
                        start = np.random.randint(0, arr.shape[0] - self.max_len + 1)
                        aug_arr = arr[start:start+self.max_len]
                    else:
                        aug_arr = arr
                elif self.aug_mode == 'entropy':
                    full_entropy = compute_n_gram_entropy_jit(arr, n)
                    aug_arr = improved_entropy_based_crop_jit(arr, self.max_len, full_entropy, n,
                                                              num_candidates=NUM_CANDIDATES,
                                                              offset_ratio=OFFSET_RATIO,
                                                              alpha=ALPHA, beta=BETA)
                elif self.aug_mode == 'r_based':
                    ratio_whole_seq = ratio_val
                    aug_arr = improved_ratio_based_crop_jit(arr, self.max_len, ratio_whole_seq,
                                                            self.entropies_array, self.counts_array, n, chunk_length,
                                                            num_candidates=NUM_CANDIDATES,
                                                            offset_ratio=OFFSET_RATIO,
                                                            alpha=ALPHA, beta=BETA)
                elif self.aug_mode == 'complete' or self.aug_mode == 'full':
                    aug_arr = arr
                else:
                    aug_arr = arr
                self.precomputed_aug.append(aug_arr)
        else:
            self.precomputed_aug = None

    def __len__(self):
        return len(self.seqs_int_arrays)
    
    def __getitem__(self, idx):
        label = self.labels[idx]
        if self.precomputed_aug is not None:
            arr_cropped = self.precomputed_aug[idx]
            ratio_val = self.precomputed_ratio[idx]
        else:
            arr = self.seqs_int_arrays[idx]
            ratio_val = calculate_ratio_jit(arr, n, self.entropies_array, self.counts_array, chunk_length)
            if self.aug_mode == 'classic':
                arr_cropped = improved_random_crop_jit(arr, self.max_len, offset_ratio=OFFSET_RATIO)
            elif self.aug_mode == 'kolmogorov':
                arr_cropped = kolmogorov_based_crop(arr, self.max_len, offset_ratio=OFFSET_RATIO, pick='max', num_candidates=NUM_CANDIDATES)
            elif self.aug_mode == 'none':
                if arr.shape[0] > self.max_len:
                    start = np.random.randint(0, arr.shape[0] - self.max_len + 1)
                    arr_cropped = arr[start:start+self.max_len]
                else:
                    arr_cropped = arr
            elif self.aug_mode == 'entropy':
                full_entropy = compute_n_gram_entropy_jit(arr, n)
                arr_cropped = improved_entropy_based_crop_jit(arr, self.max_len, full_entropy, n,
                                                              num_candidates=NUM_CANDIDATES,
                                                              offset_ratio=OFFSET_RATIO,
                                                              alpha=ALPHA, beta=BETA)
            elif self.aug_mode == 'r_based':
                ratio_whole_seq = ratio_val
                arr_cropped = improved_ratio_based_crop_jit(arr, self.max_len, ratio_whole_seq,
                                                            self.entropies_array, self.counts_array, n, chunk_length,
                                                            num_candidates=NUM_CANDIDATES,
                                                            offset_ratio=OFFSET_RATIO,
                                                            alpha=ALPHA, beta=BETA)
            elif self.aug_mode == 'complete' or self.aug_mode == 'full':
                arr_cropped = arr
            else:
                arr_cropped = arr
        final_arr = np.zeros(self.max_len, dtype=np.int32)
        length = min(len(arr_cropped), self.max_len)
        final_arr[:length] = arr_cropped[:length]
        seq_tensor = torch.tensor(final_arr, dtype=torch.long)
        return seq_tensor, torch.tensor([ratio_val], dtype=torch.float32), label

# =============================================================================
# Model definition (simple CNN)
# =============================================================================
class SmallCNNClassifier(nn.Module):
    def __init__(self, vocab_size, token_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, token_dim, padding_idx=PAD_ID)
        self.conv1 = nn.Conv1d(in_channels=token_dim, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(MODEL_DROPOUT)
        self.relu = nn.ReLU()
        self.fc_final = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = x.transpose(1, 2)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).squeeze(2)
        x = self.dropout(x)
        logits = self.fc_final(x)
        return logits

criterion = nn.CrossEntropyLoss()

def train_model_fn(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for sequences, ratio, labels in loader:
        sequences, ratio, labels = sequences.to(DEVICE), ratio.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * sequences.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    return running_loss / total, correct / total

def evaluate_model_fn(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for sequences, ratio, labels in loader:
            sequences, ratio, labels = sequences.to(DEVICE), ratio.to(DEVICE), labels.to(DEVICE)
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * sequences.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    accuracy = correct / total
    rec = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')
    return running_loss / total, accuracy, rec, f1, all_preds, all_labels

def measure_usage(model):
    process = psutil.Process(os.getpid())
    cpu_percent = process.cpu_percent(interval=None)
    ram_mb = process.memory_info().rss / (1024 * 1024)
    if torch.cuda.is_available():
        gpu_alloc_mb = torch.cuda.memory_allocated(DEVICE) / (1024 * 1024)
        gpu_reserved_mb = torch.cuda.memory_reserved(DEVICE) / (1024 * 1024)
    else:
        gpu_alloc_mb = 0.0
        gpu_reserved_mb = 0.0
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    model_size_mb = param_bytes / (1024 * 1024)
    return cpu_percent, ram_mb, gpu_alloc_mb, gpu_reserved_mb, model_size_mb

def get_gpu_metrics():
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        gpu_load = util.gpu
        gpu_vram_used = mem.used / (1024 * 1024)
        gpu_temp = temp
        pynvml.nvmlShutdown()
        return {"gpu_load": gpu_load, "gpu_vram_used": gpu_vram_used, "gpu_temp": gpu_temp}
    except:
        return {"gpu_load": 0, "gpu_vram_used": 0, "gpu_temp": 0}

# =============================================================================
# MAIN
# =============================================================================
def main():
    iterations = 40
    test_csv  = "test_set.csv"
    test_df = pd.read_csv(test_csv)
    if "Type" in test_df.columns:
        test_df = load_csv_as_df(test_csv)
    else:
        test_df = test_df.rename(columns={'Sequence': 'sequence'})
    test_df['sequence'] = test_df['sequence'].str.replace("[^ACGT]", "", regex=True).str.upper()
    test_df['sequence'] = test_df['sequence'].apply(lambda s: add_noise_to_sequence(s, NOISE_LEVEL))
    test_arrays  = [seqstring_to_intarray(s) for s in test_df['sequence']]
    
    # Compute the global distribution and define entropies_array and counts_array
    global_distribution = load_or_compute_distribution(n, chunk_length)
    entropies_array = np.array([x[0] for x in global_distribution], dtype=np.float64)
    counts_array = np.array([x[1] for x in global_distribution], dtype=np.float64)
    
    # Precompute test ratios and entropies (optionally for future analyses)
    def calc_ratio_python(a):
        return calculate_ratio_jit(a, n, entropies_array, counts_array, chunk_length)
    test_ratio = [calc_ratio_python(a) for a in tqdm(test_arrays, desc="Computing test ratios", unit="seq")]
    
    def calc_entropy_python(a):
        return compute_n_gram_entropy_jit(a, n)
    test_entropies = [calc_entropy_python(a) for a in tqdm(test_arrays, desc="Computing test entropies", unit="seq")]
    
    # Example of real_test_labels (modify if necessary)
    real_test_labels = [4, 4, 2, 0, 5, 0, 5, 2, 3, 0, 3, 2, 1, 3, 3, 2, 5, 2, 2, 2, 3, 0, 4, 5, 0,
                        4, 2, 2, 2, 2, 0, 2, 5, 0, 5, 0, 2, 4, 4, 5, 4, 3, 4, 4, 2, 5, 3, 4, 0,
                        1, 3, 2, 3, 2, 2, 5, 0, 5, 4, 2, 0, 2, 2, 2, 2, 5, 3, 4, 5, 5, 5, 2, 1,
                        5, 0, 0, 3, 5, 5, 1, 4, 3, 0, 0, 2, 4, 5, 3, 2, 4, 2, 0, 0, 5, 4, 2, 4,
                        0, 3, 0, 2, 2, 1, 0, 2, 3, 2, 2, 2, 2, 2, 0, 3, 0, 3, 3, 2, 2, 2, 3, 5,
                        0, 5, 3, 4, 2, 5, 1, 0, 2, 2, 5, 4, 1, 1, 2, 1, 0, 2, 2, 4, 0, 5, 0, 1,
                        1, 0, 2, 0, 0, 5, 5, 1, 5, 2, 4, 4, 2, 5, 2, 0, 1, 3, 3, 2, 2, 4, 3, 0,
                        0, 1, 2, 5, 0, 2, 1, 5, 3, 4, 5, 4, 5, 4, 4, 5, 2, 2, 2, 5, 3, 5, 2, 2,
                        5, 5, 5, 0, 0, 4, 0, 0, 2, 2, 0, 0, 0, 4, 2, 1, 1, 0, 0, 0, 0, 2, 5, 2,
                        2, 3, 4, 5, 3, 0, 3, 2, 3, 5, 4, 3, 5, 4, 4, 5, 5, 3, 4, 2, 5, 5, 2, 0,
                        0, 3, 3, 3, 4, 0, 1, 5, 0, 5, 2, 1, 1, 0, 1, 2, 5, 5, 4, 0, 2, 5, 0, 2,
                        2, 0, 0, 4, 3, 0, 2, 0, 1, 0, 0, 2, 2, 2, 5, 0, 5, 3, 0, 2, 3, 2, 2, 3,
                        2, 0, 2, 5, 5, 1, 0, 5, 1, 0, 5, 5, 0, 3, 0, 5, 4, 5, 2, 3, 1, 3, 2, 0,
                        5, 4, 4, 1, 2, 4, 3, 4, 0, 2, 2, 3, 0, 0, 0, 0, 1, 0, 4, 1, 2, 2, 3, 1,
                        4, 0, 4, 3, 0, 0, 2, 2, 1, 4, 3, 3, 2, 1, 4, 0, 1, 0, 1, 0, 1, 1, 2, 4,
                        5, 0, 5, 2, 0, 5, 3, 0, 0, 0, 1, 2, 4, 5, 2, 0, 0, 3, 1, 0, 5, 2, 5, 2,
                        3, 1, 5, 5, 2, 2, 1, 1, 5, 2, 0, 2, 1, 4, 0]
    
    # Define the updated list of variants (including "Full")
    model_variants_updated = [
        {"name": "Entropy",  "model": "small", "aug_mode": "entropy", "config": group_config},
        {"name": "Ratio",    "model": "small", "aug_mode": "r_based", "config": group_config},
        {"name": "Random",   "model": "small", "aug_mode": "classic", "config": group_config},
        {"name": "Kolmogorov", "model": "small", "aug_mode": "kolmogorov", "config": group_config},
        {"name": "None",     "model": "small", "aug_mode": "none",    "config": group_config},
        {"name": "Full",     "model": "small", "aug_mode": "complete",    "config": group_config},
    ]
    
    # Initialize aggregated_results and per_class_precision using the updated list
    aggregated_results = { variant["name"]: {"accuracy": [], "recall": [], "f1": [], "predictions": []} for variant in model_variants_updated }
    per_class_precision = { variant["name"]: { str(c): [] for c in range(NUM_CLASSES) } for variant in model_variants_updated }
    
    # Start iterations
    for it in range(iterations):
        print(f"\n================= Iteration {it+1}/{iterations} =================")
        train_csv = "training_set.csv"
        dev_csv   = "development_set.csv"
        print("\n================= LOAD CSV (train and dev) =================")
        train_df = load_csv_as_df(train_csv)
        train_df = train_df.sample(frac=TRAIN_PERCENT, random_state=42).reset_index(drop=True)
        dev_df = load_csv_as_df(dev_csv)
        dev_df = dev_df.sample(frac=DEV_PERCENT, random_state=42).reset_index(drop=True)
        for df in [train_df, dev_df]:
            df['sequence'] = df['sequence'].str.replace("[^ACGT]", "", regex=True).str.upper()
            df['sequence'] = df['sequence'].apply(lambda s: add_noise_to_sequence(s, NOISE_LEVEL))
        train_arrays = [seqstring_to_intarray(s) for s in train_df['sequence']]
        dev_arrays   = [seqstring_to_intarray(s) for s in dev_df['sequence']]
        train_labels = train_df['label'].tolist() if 'label' in train_df.columns else None
        dev_labels   = dev_df['label'].tolist() if 'label' in dev_df.columns else None
        
        variant_results_iter = {}
        iteration_predictions = {}  # Predizioni sul test set per ciascuna variante in questa iterazione
        
        # Addestramento e validazione per ciascuna variante
        for variant in model_variants_updated:
            name = variant["name"]
            config = variant["config"]
            aug_mode = variant["aug_mode"]
            print(f"\n==== VARIANT: {name} ====")
            model = SmallCNNClassifier(vocab_size=vocab_size,
                                       token_dim=config["TOKEN_DIM"],
                                       num_classes=NUM_CLASSES).to(DEVICE)
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
            train_ds = SequenceDataset(
                seqs_int_arrays=train_arrays,
                labels_list=train_labels,
                max_len=config["SEQ_LEN"],
                entropies_array=entropies_array,
                counts_array=counts_array,
                aug_mode=aug_mode,
                precompute_aug=True
            )
            dev_ds = SequenceDataset(
                seqs_int_arrays=dev_arrays,
                labels_list=dev_labels,
                max_len=config["SEQ_LEN"],
                entropies_array=entropies_array,
                counts_array=counts_array,
                aug_mode=aug_mode,
                precompute_aug=True
            )
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
            dev_loader   = DataLoader(dev_ds, batch_size=BATCH_SIZE, shuffle=False)
            
            t0 = time.time()
            for ep in range(EPOCHS):
                train_model_fn(model, train_loader, optimizer, criterion)
            training_time = time.time() - t0

            t1 = time.time()
            _, dev_acc, dev_rec, dev_f1, _, _ = evaluate_model_fn(model, dev_loader, criterion)
            inference_time = time.time() - t1
            print(f"DEV results => Acc={dev_acc:.3f}, Rec={dev_rec:.3f}, F1={dev_f1:.3f}")
            variant_results_iter[name] = {"model": model}
        
        # Valutazione sul test set per ciascuna variante
        for variant in model_variants_updated:
            name = variant["name"]
            model = variant_results_iter[name]["model"]
            model.eval()
            test_ds = SequenceDataset(
                seqs_int_arrays=test_arrays,
                labels_list=[0]*len(test_arrays),  # placeholder
                max_len=variant["config"]["SEQ_LEN"],
                entropies_array=entropies_array,
                counts_array=counts_array,
                aug_mode=variant["aug_mode"],
                precompute_aug=True
            )
            test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

            preds = []
            with torch.no_grad():
                for sequences, ratio, _ in test_loader:
                    sequences, ratio = sequences.to(DEVICE), ratio.to(DEVICE)
                    outputs = model(sequences)
                    _, predicted = torch.max(outputs, 1)
                    preds.extend(predicted.cpu().numpy())
            # Compute metrics on the test set for this iteration
            acc = accuracy_score(real_test_labels, preds)
            rec = recall_score(real_test_labels, preds, average='macro')
            f1_ = f1_score(real_test_labels, preds, average='macro')
            print(f"\n[TEST] {name}: acc={acc:.3f}, rec={rec:.3f}, f1={f1_:.3f}")
            aggregated_results[name]["accuracy"].append(acc)
            aggregated_results[name]["recall"].append(rec)
            aggregated_results[name]["f1"].append(f1_)
            aggregated_results[name]["predictions"].append(preds)
            iteration_predictions[name] = preds

            # Calcola il classification report per la variante corrente e aggiorna per_class_precision
            rep = classification_report(real_test_labels, preds, output_dict=True)
            print(f"\n[Classification Report] {name}")
            print(classification_report(real_test_labels, preds, digits=3))
            for c in range(NUM_CLASSES):
                # Se una classe non è presente nel report, assegna precisione 0.0
                class_rep = rep.get(str(c), {'precision': 0.0})
                per_class_precision[name][str(c)].append(class_rep['precision'])
        
        # Confronto specifico per "Entropy" e "Ratio"
        if "Entropy" in iteration_predictions and "Ratio" in iteration_predictions:
            print("\n=== Confronto per classe per iterazione (Entropy vs Ratio) ===")
            class_advantage = {}
            ratio_advantage_count = 0
            entropy_advantage_count = 0
            for c in range(NUM_CLASSES):
                ratio_correct = 0
                entropy_correct = 0
                total_class = 0
                for i, true_label in enumerate(real_test_labels):
                    if true_label == c:
                        total_class += 1
                        if iteration_predictions["Ratio"][i] == true_label:
                            ratio_correct += 1
                        if iteration_predictions["Entropy"][i] == true_label:
                            entropy_correct += 1
                        if (iteration_predictions["Ratio"][i] == true_label) and (iteration_predictions["Entropy"][i] != true_label):
                            ratio_advantage_count += 1
                        if (iteration_predictions["Entropy"][i] == true_label) and (iteration_predictions["Ratio"][i] != true_label):
                            entropy_advantage_count += 1
                class_advantage[c] = (ratio_correct, entropy_correct, total_class)
            
            for c in range(NUM_CLASSES):
                ratio_corr, entropy_corr, tot = class_advantage[c]
                print(f"Classe {c}: Totale={tot}, Ratio Correct={ratio_corr}, Entropy Correct={entropy_corr}")
            print(f"\nNumero di casi in cui Ratio è corretto e Entropy sbaglia: {ratio_advantage_count}")
            print(f"Numero di casi in cui Entropy è corretto e Ratio sbaglia: {entropy_advantage_count}")
        else:
            print("\nNon è possibile confrontare i metodi in questa iterazione (mancano alcune predizioni).")
    
    # ==========================
    # Analisi aggregate: per ogni variante, per ciascuna classe,
    # calcola la precisione minima, massima e media, e stampa anche le medie globali
    # ==========================
    print("\n=== ANALISI PER CLASSE (Precisione) AGGREGATA ===")
    for variant in aggregated_results:
        print(f"\nVariant: {variant}")
        for c in range(NUM_CLASSES):
            precision_values = per_class_precision[variant][str(c)]
            if len(precision_values) > 0:
                min_precision = min(precision_values)
                max_precision = max(precision_values)
                mean_precision = sum(precision_values) / len(precision_values)
                print(f"  Classe {c}: Min Precision = {min_precision:.3f}, Max Precision = {max_precision:.3f}, Mean Precision = {mean_precision:.3f}")
            else:
                print(f"  Classe {c}: Nessun dato di precisione disponibile.")
    
    print("\n=== ANALISI AGGREGATA PER VARIANTI (GLOBALI) ===")
    for name, res in aggregated_results.items():
        acc_values = res["accuracy"]
        rec_values = res["recall"]
        f1_values = res["f1"]
        min_acc = min(acc_values)
        max_acc = max(acc_values)
        mean_acc = sum(acc_values) / len(acc_values)
        min_rec = min(rec_values)
        max_rec = max(rec_values)
        mean_rec = sum(rec_values) / len(rec_values)
        min_f1 = min(f1_values)
        max_f1 = max(f1_values)
        mean_f1 = sum(f1_values) / len(f1_values)
        σ = statistics.stdev(acc_values)
        me95 = 1.96 * σ / math.sqrt(len(acc_values))
        print(f"  Accuracy: min={min_acc:.3f}, max={max_acc:.3f}, mean={mean_acc:.3f} ±{me95:.3f} (σ={σ:.3f})")
        print(f"  Recall:   Min = {min_rec:.3f}, Max = {max_rec:.3f}, Mean = {mean_rec:.3f}")
        print(f"  F1:       Min = {min_f1:.3f}, Max = {max_f1:.3f}, Mean = {mean_f1:.3f}")
        n_acc   = len(acc_values)
        crit_acc = t.ppf(0.975, df=n_acc-1)
        σ_acc    = statistics.stdev(acc_values)
        me95_acc = crit_acc * σ_acc / math.sqrt(n_acc)
        
        n_rec   = len(rec_values)
        crit_rec = t.ppf(0.975, df=n_rec-1)
        σ_rec    = statistics.stdev(rec_values)
        me95_rec = crit_rec * σ_rec / math.sqrt(n_rec)
        
        n_f1   = len(f1_values)
        crit_f1 = t.ppf(0.975, df=n_f1-1)
        σ_f1    = statistics.stdev(f1_values)
        me95_f1 = crit_f1 * σ_f1 / math.sqrt(n_f1)
        
        print(f"  Accuracy: min={min_acc:.3f}, max={max_acc:.3f}, mean={mean_acc:.3f} ±{me95_acc:.3f} (σ={σ_acc:.3f})")
        print(f"  Recall:   Min={min_rec:.3f}, Max={max_rec:.3f}, Mean={mean_rec:.3f} ±{me95_rec:.3f} (σ={σ_rec:.3f})")
        print(f"  F1:       Min={min_f1:.3f}, Max={max_f1:.3f}, Mean={mean_f1:.3f} ±{me95_f1:.3f} (σ={σ_f1:.3f})")


if __name__ == "__main__":
    main()

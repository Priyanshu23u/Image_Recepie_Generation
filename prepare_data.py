# prepare_data.py - Prepare your custom dataset
import os
import json
import pickle
from collections import Counter
import torch
from PIL import Image

class Vocabulary:
    def __init__(self):
        self.word2idx = {'<pad>': 0, '<start>': 1, '<end>': 2, '<unk>': 3}
        self.idx2word = {0: '<pad>', 1: '<start>', 2: '<end>', 3: '<unk>'}
        self.word_count = Counter()
        
    def add_word(self, word):
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        self.word_count[word] += 1
    
    def encode_sequence(self, sequence):
        return [self.word2idx.get(word, self.word2idx['<unk>']) for word in sequence]
    
    def __len__(self):
        return len(self.word2idx)

def prepare_custom_dataset(data_path, output_path):
    """
    Prepare your custom dataset
    
    Expected input format:
    - data_path should contain:
      - images/ directory with food images
      - annotations.json with format:
        [
          {
            "image_path": "image1.jpg",
            "ingredients": ["ingredient1", "ingredient2", ...],
            "instructions": ["step1", "step2", ...]
          },
          ...
        ]
    """
    
    # Load annotations
    with open(os.path.join(data_path, 'annotations.json'), 'r') as f:
        annotations = json.load(f)
    
    # Create vocabularies
    ingr_vocab = Vocabulary()
    instr_vocab = Vocabulary()
    
    # Process annotations
    processed_data = []
    
    for annotation in annotations:
        # Process ingredients
        ingredients = annotation['ingredients']
        for ingredient in ingredients:
            ingr_vocab.add_word(ingredient.lower().strip())
        
        # Process instructions
        instructions = []
        for instruction in annotation['instructions']:
            words = instruction.lower().strip().split()
            instructions.extend(words)
            for word in words:
                instr_vocab.add_word(word)
        
        # Encode sequences
        ingr_encoded = [ingr_vocab.word2idx['<start>']] + \
                      ingr_vocab.encode_sequence([ing.lower().strip() for ing in ingredients]) + \
                      [ingr_vocab.word2idx['<end>']]
        
        instr_encoded = [instr_vocab.word2idx['<start>']] + \
                       instr_vocab.encode_sequence([w.lower().strip() for w in ' '.join(annotation['instructions']).split()]) + \
                       [instr_vocab.word2idx['<end>']]
        
        processed_data.append({
            'image_path': annotation['image_path'],
            'ingredients': ingr_encoded,
            'instructions': instr_encoded,
            'id': len(processed_data)
        })
    
    # Split data (80% train, 20% val)
    split_idx = int(0.8 * len(processed_data))
    train_data = processed_data[:split_idx]
    val_data = processed_data[split_idx:]
    
    # Save processed data
    os.makedirs(output_path, exist_ok=True)
    
    with open(os.path.join(output_path, 'train_metadata.json'), 'w') as f:
        json.dump(train_data, f)
    
    with open(os.path.join(output_path, 'val_metadata.json'), 'w') as f:
        json.dump(val_data, f)
    
    # Save vocabularies
    with open(os.path.join(output_path, 'ingr_vocab.pkl'), 'wb') as f:
        pickle.dump(ingr_vocab, f)
    
    with open(os.path.join(output_path, 'instr_vocab.pkl'), 'wb') as f:
        pickle.dump(instr_vocab, f)
    
    print(f"Dataset prepared successfully!")
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    print(f"Ingredient vocabulary size: {len(ingr_vocab)}")
    print(f"Instruction vocabulary size: {len(instr_vocab)}")

if __name__ == '__main__':
    prepare_custom_dataset('./raw_data', './data')

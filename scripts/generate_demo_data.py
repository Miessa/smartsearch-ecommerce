#!/usr/bin/env python3
"""
Generate synthetic e-commerce product data for testing.

This creates a larger dataset than the sample for more realistic testing.

Usage:
    python scripts/generate_demo_data.py --output data/demo_products.csv --size 1000

Author: Michel Wilfred Essono
"""

import argparse
import pandas as pd
import random
from pathlib import Path


# Product templates
CATEGORIES = {
    'Electronics': {
        'Laptop': [
            'Gaming Laptop {} Intel Core i7',
            'Ultrabook {} 13-inch Lightweight',
            'Business Laptop {} Professional',
            'Student Laptop {} Budget Friendly',
            '2-in-1 Convertible Laptop {}'
        ],
        'Phone': [
            'Smartphone {} 5G Unlocked',
            'Budget Phone {} Android',
            'Flagship Phone {} Pro Max',
            'Rugged Phone {} Waterproof',
            'Senior Phone {} Large Display'
        ],
        'Headphones': [
            'Wireless Headphones {} Bluetooth',
            'Noise Cancelling Headphones {} Premium',
            'Gaming Headset {} RGB Lights',
            'Sports Earbuds {} Waterproof',
            'Studio Headphones {} Professional'
        ]
    },
    'Sports & Outdoors': {
        'Shoes': [
            'Running Shoes {} Lightweight',
            'Basketball Shoes {} High Top',
            'Hiking Boots {} Waterproof',
            'Training Shoes {} Cross-Fit',
            'Tennis Shoes {} Professional'
        ],
        'Equipment': [
            'Yoga Mat {} Extra Thick',
            'Resistance Bands {} Set of 5',
            'Dumbbells {} Adjustable Weight',
            'Jump Rope {} Speed Training',
            'Foam Roller {} Muscle Recovery'
        ]
    },
    'Home & Kitchen': {
        'Appliances': [
            'Coffee Maker {} Programmable',
            'Blender {} High Power',
            'Air Fryer {} Large Capacity',
            'Toaster {} 4-Slice',
            'Electric Kettle {} Fast Boil'
        ],
        'Cookware': [
            'Non-Stick Pan Set {} 10-Piece',
            'Cast Iron Skillet {} Pre-Seasoned',
            'Stainless Steel Pot Set {}',
            'Baking Sheet Set {} Non-Stick',
            'Knife Set {} Professional'
        ]
    }
}

BRANDS = [
    'TechPro', 'SmartBuy', 'EliteGear', 'ProLine', 'MaxPerform',
    'UltraMax', 'PowerTech', 'PrimeChoice', 'ValuePlus', 'TopQuality'
]

ADJECTIVES = [
    'premium', 'deluxe', 'professional', 'advanced', 'modern',
    'sleek', 'durable', 'efficient', 'innovative', 'ergonomic',
    'compact', 'portable', 'versatile', 'reliable', 'high-performance'
]

FEATURES = [
    'long battery life', 'fast charging', 'easy setup', 'user-friendly',
    'energy efficient', 'space-saving design', 'multi-functional',
    'eco-friendly materials', 'premium build quality', 'smart features',
    'wireless connectivity', 'voice control', 'app integration',
    'adjustable settings', 'quiet operation'
]


def generate_description(product_name, category):
    """Generate a product description."""
    adj = random.choice(ADJECTIVES)
    features = random.sample(FEATURES, k=random.randint(2, 4))
    
    desc = f"{adj.capitalize()} {product_name.lower()} featuring {features[0]}"
    
    if len(features) > 1:
        desc += f", {features[1]}"
    
    if len(features) > 2:
        desc += f", and {features[2]}"
    
    desc += f". Perfect for everyday use and {category.lower()} enthusiasts."
    
    if random.random() > 0.5:
        desc += f" Includes {random.choice(['warranty', '30-day return', 'free shipping', 'gift box'])}."
    
    return desc


def generate_products(size=1000):
    """Generate synthetic product data."""
    products = []
    product_id = 1
    
    for _ in range(size):
        # Select random category and subcategory
        main_cat = random.choice(list(CATEGORIES.keys()))
        sub_cat = random.choice(list(CATEGORIES[main_cat].keys()))
        
        # Select random product template
        template = random.choice(CATEGORIES[main_cat][sub_cat])
        brand = random.choice(BRANDS)
        
        # Generate product
        title = template.format(brand)
        description = generate_description(title, main_cat)
        
        # Generate price based on category
        if main_cat == 'Electronics':
            if sub_cat == 'Laptop':
                price = round(random.uniform(399, 2499), 2)
            elif sub_cat == 'Phone':
                price = round(random.uniform(149, 1299), 2)
            else:
                price = round(random.uniform(29, 399), 2)
        elif main_cat == 'Sports & Outdoors':
            price = round(random.uniform(19, 199), 2)
        else:
            price = round(random.uniform(24, 299), 2)
        
        product = {
            'product_id': f'P{product_id:06d}',
            'title': title,
            'description': description,
            'price': price,
            'category': f'{main_cat} > {sub_cat}'
        }
        
        products.append(product)
        product_id += 1
    
    return products


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic product data'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='data/demo_products.csv',
        help='Output CSV file path'
    )
    
    parser.add_argument(
        '--size',
        type=int,
        default=1000,
        help='Number of products to generate'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    
    print(f"Generating {args.size} products...")
    products = generate_products(args.size)
    
    # Convert to DataFrame
    df = pd.DataFrame(products)
    
    # Create output directory
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    df.to_csv(args.output, index=False)
    
    print(f"\nGenerated {len(products)} products")
    print(f"Saved to: {args.output}")
    print(f"\nSample products:")
    print(df.head(3).to_string(index=False))
    
    print(f"\nCategory distribution:")
    print(df['category'].value_counts())


if __name__ == '__main__':
    main()

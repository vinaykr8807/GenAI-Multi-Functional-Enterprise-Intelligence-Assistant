# Prediction script for the Enterprise Intelligence Assistant

import pandas as pd
import numpy as np
from preprocessing import preprocess_sales_data, create_features
from model import load_model, SalesPredictor
import argparse
import os

def predict_sales(input_file, output_file=None):
    """Make sales predictions on new data"""
    print(f"Making sales predictions on {input_file}...")
    
    # Load model
    try:
        model = load_model("../models/sales_predictor.pkl")
        print("Sales prediction model loaded successfully")
    except FileNotFoundError:
        print("Sales prediction model not found. Please train the model first.")
        return
    
    # Load and preprocess data
    try:
        df = pd.read_csv(input_file)
        print(f"Loaded {len(df)} records for prediction")
    except FileNotFoundError:
        print(f"Input file {input_file} not found.")
        return
    
    # Preprocess data
    df = preprocess_sales_data(df)
    df = create_features(df, 'sales')
    
    # Make predictions
    try:
        predictions = model.predict(df)
        df['Predicted_Sales'] = predictions
        
        print(f"Predictions completed!")
        print(f"Average predicted sales: ${np.mean(predictions):.2f}")
        
        # Save results
        if output_file:
            df.to_csv(output_file, index=False)
            print(f"Results saved to {output_file}")
        
        return df
        
    except Exception as e:
        print(f"Error making predictions: {str(e)}")
        return None

def predict_customer_value(customer_id, historical_data):
    """Predict customer lifetime value"""
    print(f"Predicting value for customer {customer_id}...")
    
    # Filter data for specific customer
    customer_data = historical_data[historical_data['Customer ID'] == customer_id]
    
    if customer_data.empty:
        print(f"No data found for customer {customer_id}")
        return None
    
    # Calculate metrics
    total_sales = customer_data['Sales'].sum()
    order_count = len(customer_data)
    avg_order_value = total_sales / order_count
    
    # Simple CLV calculation (can be enhanced with ML models)
    # CLV = Average Order Value × Purchase Frequency × Customer Lifespan
    purchase_frequency = order_count / 12  # assuming 12 months of data
    customer_lifespan = 24  # assume 24 months average lifespan
    
    clv = avg_order_value * purchase_frequency * customer_lifespan
    
    print(f"Customer {customer_id} metrics:")
    print(f"  Total Sales: ${total_sales:.2f}")
    print(f"  Order Count: {order_count}")
    print(f"  Average Order Value: ${avg_order_value:.2f}")
    print(f"  Predicted CLV: ${clv:.2f}")
    
    return {
        'customer_id': customer_id,
        'total_sales': total_sales,
        'order_count': order_count,
        'avg_order_value': avg_order_value,
        'predicted_clv': clv
    }

def main():
    """Main prediction function"""
    parser = argparse.ArgumentParser(description='Make predictions using trained models')
    parser.add_argument('--input', required=True, help='Input CSV file for predictions')
    parser.add_argument('--output', help='Output CSV file for results')
    parser.add_argument('--type', choices=['sales', 'clv'], default='sales', help='Type of prediction')
    parser.add_argument('--customer_id', help='Customer ID for CLV prediction')
    
    args = parser.parse_args()
    
    if args.type == 'sales':
        predict_sales(args.input, args.output)
    elif args.type == 'clv' and args.customer_id:
        df = pd.read_csv(args.input)
        predict_customer_value(args.customer_id, df)
    else:
        print("Please specify valid prediction type and parameters")

if __name__ == "__main__":
    main()
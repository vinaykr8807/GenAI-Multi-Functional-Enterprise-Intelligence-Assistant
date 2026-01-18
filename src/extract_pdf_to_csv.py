"""
PDF Data Extraction Script
Extracts structured data from PDF reports and converts to CSV for analytics
"""

import os
import re
import pandas as pd
from pathlib import Path
import PyPDF2
from datetime import datetime

# Output directory for extracted CSV files
OUTPUT_DIR = "Data/Extracted_PDFs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file"""
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text()
            return text
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return None

def extract_invoice_data(pdf_path):
    """Extract structured data from invoice PDFs"""
    text = extract_text_from_pdf(pdf_path)
    if not text:
        return None
    
    # Extract invoice number
    invoice_match = re.search(r'invoice[_\s]?(\d+)', pdf_path, re.IGNORECASE)
    invoice_num = invoice_match.group(1) if invoice_match else "Unknown"
    
    # Extract amounts (looking for currency patterns)
    amounts = re.findall(r'\$?\s*(\d+[,\d]*\.?\d*)', text)
    total_amount = float(amounts[-1].replace(',', '')) if amounts else 0
    
    # Extract date patterns
    date_match = re.search(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', text)
    date = date_match.group(1) if date_match else datetime.now().strftime('%m/%d/%Y')
    
    return {
        'invoice_number': invoice_num,
        'date': date,
        'amount': total_amount,
        'source_file': os.path.basename(pdf_path)
    }

def extract_purchase_order_data(pdf_path):
    """Extract structured data from purchase order PDFs"""
    text = extract_text_from_pdf(pdf_path)
    if not text:
        return None
    
    # Extract PO number
    po_match = re.search(r'purchase[_\s]?orders[_\s]?(\d+)', pdf_path, re.IGNORECASE)
    po_num = po_match.group(1) if po_match else "Unknown"
    
    # Extract amounts
    amounts = re.findall(r'\$?\s*(\d+[,\d]*\.?\d*)', text)
    total_amount = float(amounts[-1].replace(',', '')) if amounts else 0
    
    # Extract date
    date_match = re.search(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', text)
    date = date_match.group(1) if date_match else datetime.now().strftime('%m/%d/%Y')
    
    return {
        'po_number': po_num,
        'date': date,
        'amount': total_amount,
        'source_file': os.path.basename(pdf_path)
    }

def extract_shipping_order_data(pdf_path):
    """Extract structured data from shipping order PDFs"""
    text = extract_text_from_pdf(pdf_path)
    if not text:
        return None
    
    # Extract order number
    order_match = re.search(r'order[_\s]?(\d+)', pdf_path, re.IGNORECASE)
    order_num = order_match.group(1) if order_match else "Unknown"
    
    # Extract date
    date_match = re.search(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', text)
    date = date_match.group(1) if date_match else datetime.now().strftime('%m/%d/%Y')
    
    # Look for shipping status keywords
    status = "Delivered"
    if "pending" in text.lower():
        status = "Pending"
    elif "transit" in text.lower():
        status = "In Transit"
    
    return {
        'order_number': order_num,
        'date': date,
        'status': status,
        'source_file': os.path.basename(pdf_path)
    }

def extract_inventory_report_data(pdf_path):
    """Extract structured data from inventory report PDFs"""
    text = extract_text_from_pdf(pdf_path)
    if not text:
        return None
    
    # Extract report date from filename
    date_match = re.search(r'(\d{4}-\d{2})', pdf_path)
    report_date = date_match.group(1) if date_match else datetime.now().strftime('%Y-%m')
    
    # Extract numbers (stock quantities)
    numbers = re.findall(r'\b(\d+)\b', text)
    total_items = sum([int(n) for n in numbers[:10]]) if numbers else 0
    
    return {
        'report_date': report_date,
        'total_items': total_items,
        'source_file': os.path.basename(pdf_path)
    }

def process_pdf_directory(directory, extract_function, output_filename):
    """Process all PDFs in a directory and save to CSV"""
    pdf_files = list(Path(directory).glob('*.pdf'))
    
    if not pdf_files:
        print(f"No PDF files found in {directory}")
        return
    
    print(f"Processing {len(pdf_files)} PDFs from {directory}...")
    
    data_list = []
    for i, pdf_path in enumerate(pdf_files[:100], 1):  # Limit to 100 files for speed
        if i % 10 == 0:
            print(f"  Processed {i}/{min(100, len(pdf_files))} files...")
        
        data = extract_function(str(pdf_path))
        if data:
            data_list.append(data)
    
    if data_list:
        df = pd.DataFrame(data_list)
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        df.to_csv(output_path, index=False)
        print(f"[OK] Saved {len(df)} records to {output_path}\n")
        return df
    else:
        print(f"[WARNING] No data extracted from {directory}\n")
        return None

def main():
    """Main extraction process"""
    print("=" * 60)
    print("PDF DATA EXTRACTION TO CSV")
    print("=" * 60)
    print()
    
    # Define PDF directories and their extraction functions
    pdf_sources = [
        {
            'directory': 'Data/Company Documents Dataset - Unstructured Data/CompanyDocuments/invoices',
            'function': extract_invoice_data,
            'output': 'invoices_extracted.csv'
        },
        {
            'directory': 'Data/Company Documents Dataset - Unstructured Data/CompanyDocuments/PurchaseOrders',
            'function': extract_purchase_order_data,
            'output': 'purchase_orders_extracted.csv'
        },
        {
            'directory': 'Data/Company Documents Dataset - Unstructured Data/CompanyDocuments/Shipping orders',
            'function': extract_shipping_order_data,
            'output': 'shipping_orders_extracted.csv'
        },
        {
            'directory': 'Data/Company Documents Dataset - Unstructured Data/CompanyDocuments/Inventory Report',
            'function': extract_inventory_report_data,
            'output': 'inventory_reports_extracted.csv'
        }
    ]
    
    # Process each PDF source
    extracted_data = {}
    for source in pdf_sources:
        if os.path.exists(source['directory']):
            df = process_pdf_directory(
                source['directory'],
                source['function'],
                source['output']
            )
            if df is not None:
                extracted_data[source['output']] = df
        else:
            print(f"[WARNING] Directory not found: {source['directory']}\n")
    
    # Summary
    print("=" * 60)
    print("EXTRACTION COMPLETE")
    print("=" * 60)
    print(f"\nExtracted {len(extracted_data)} CSV files:")
    for filename, df in extracted_data.items():
        print(f"  - {filename}: {len(df)} records")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nThese CSV files can now be loaded in app.py for visual analytics!")

if __name__ == "__main__":
    main()

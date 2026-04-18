import csv
import os

def cleanup(filename, expected_cols):
    print(f"Cleaning up {filename}...")
    valid_rows = []
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        header = next(reader)
        valid_rows.append(header)
        for i, row in enumerate(reader):
            # Keep original rows (usually UUID or specific format) 
            # and ignore rows that break the parser
            if len(row) == expected_cols:
                valid_rows.append(row)
            else:
                print(f"Skipping bad row {i+2} in {filename} (cols found: {len(row)})")
    
    with open(filename, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(valid_rows)

if __name__ == "__main__":
    cleanup("data/users.csv", 41)
    cleanup("data/orders.csv", 63)
    cleanup("data/order_items.csv", 17)

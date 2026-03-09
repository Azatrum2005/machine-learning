import camelot

# Define the PDF file path
pdf_file_path = 'Databook.pdf'

# Extract tables from the PDF
tables = camelot.read_pdf(pdf_file_path, pages='all')

# Define the CSV file path
csv_file_path = 'PDFtables.csv'

# Write each table to a CSV file
for i, table in enumerate(tables):
    table.to_csv(f'{csv_file_path}.csv')
    print(f"Tables have been written to {csv_file_path}_*.csv")
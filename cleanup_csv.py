import csv  # Importe le module standard pour lire/écrire des fichiers CSV

def cleanup(filename, expected_cols):  # Définit la fonction de nettoyage, prend le nom de fichier et le nombre de colonnes attendu
    print(f"Cleaning up {filename}...")  
    valid_rows = []  

    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:  # Ouvre le fichier en lecture UTF-8, les caractères illisibles sont ignorés
        reader = csv.reader(f)       # Crée un lecteur CSV qui parse automatiquement les lignes
        header = next(reader)        # Lit la première ligne (l'en-tête) et avance le curseur
        valid_rows.append(header)    # Ajoute l'en-tête à la liste des lignes valides (toujours conservé)

        for i, row in enumerate(reader):  # Parcourt les lignes restantes avec leur index (i commence à 0)
            # Keep original rows (usually UUID or specific format) 
            # and ignore rows that break the parser
            if len(row) == expected_cols:       # Vérifie que la ligne a exactement le bon nombre de colonnes
                valid_rows.append(row)          # Si oui, ajoute la ligne à la liste des valides
            else:                               # Sinon, la ligne est considérée comme corrompue
                print(f"Skipping bad row {i+2} in {filename} (cols found: {len(row)})")  # Affiche un avertissement (i+2 car i commence à 0 et la ligne 1 est le header)


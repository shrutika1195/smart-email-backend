import sqlite3

def add_refresh_token_column(db_path="database.db"):
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Add the new column
        cursor.execute("ALTER TABLE users ADD COLUMN refresh_token TEXT;")
        conn.commit()

        print("Column 'refresh_token' added successfully.")

    except sqlite3.OperationalError as e:
        print(f"Error: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    add_refresh_token_column()

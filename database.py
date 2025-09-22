import sqlite3

def initialize_database():
    """
    Connects to the database file and creates all necessary tables
    if they do not already exist. This ensures the application has
    the correct database schema to work with.
    """
    try:
        # Connect to the database. If it doesn't exist, it will be created.
        conn = sqlite3.connect('database.db')
        cursor = conn.cursor()

        # 1. Create the 'users' table
        # This table stores the basic information for each authenticated user.
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT NOT NULL UNIQUE
        );
        ''')
        print("Table 'users' checked/created successfully.")

        # 2. Create the 'categories' table
        # This stores the custom labels created by each user.
        # It includes the new 'alert_on_new' column for Phase 3.
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS categories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            category_name TEXT NOT NULL,
            alert_on_new BOOLEAN NOT NULL DEFAULT 0,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            UNIQUE(user_id, category_name)
        );
        ''')
        print("Table 'categories' checked/created successfully.")

        # 3. Create the 'labeled_emails' table
        # This table is the dataset for the AI model, linking emails to categories.
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS labeled_emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            email_id TEXT NOT NULL,
            anonymized_text TEXT NOT NULL,
            sender TEXT NOT NULL,
            category_id INTEGER NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            FOREIGN KEY (category_id) REFERENCES categories (id) ON DELETE CASCADE,
            UNIQUE(user_id, email_id)
        );
        ''')
        print("Table 'labeled_emails' checked/created successfully.")

        conn.commit()
        conn.close()
        print("\n✅ Database initialized successfully!")

    except sqlite3.Error as e:
        print(f"❌ An error occurred during database initialization: {e}")

if __name__ == '__main__':
    initialize_database()

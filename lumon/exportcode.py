import os

# ========= CONFIG =========
ROOT_FOLDER = r"./"   # Change this to your project path
OUTPUT_FILE = "NOTE.txt"

# Folders to ignore
IGNORE_FOLDERS = {
    "node_modules",
    ".git",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".idea",
    ".vscode"
}

# File extensions to include
INCLUDE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx",
    ".html", ".css", 
    ".env", ".yaml", ".yml",
    ".java", ".cpp", ".c", ".cs",
    ".go", ".rs", ".php"
}

# Max file size in bytes (skip huge files)
MAX_FILE_SIZE = 2 * 1024 * 1024  # 2MB


# ========= MAIN =========
def should_include(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    return ext in INCLUDE_EXTENSIONS


def write_project_to_note():
    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

        output.write("=" * 80 + "\n")
        output.write("PROJECT CODEBASE EXPORT\n")
        output.write("=" * 80 + "\n\n")

        for root, dirs, files in os.walk(ROOT_FOLDER):

            # Remove ignored folders
            dirs[:] = [d for d in dirs if d not in IGNORE_FOLDERS]

            for file in files:
                file_path = os.path.join(root, file)

                try:
                    # Skip large files
                    if os.path.getsize(file_path) > MAX_FILE_SIZE:
                        print(f"Skipped large file: {file_path}")
                        continue

                    # Skip unwanted extensions
                    if not should_include(file_path):
                        continue

                    relative_path = os.path.relpath(file_path, ROOT_FOLDER)

                    print(f"Reading: {relative_path}")

                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()

                    # Write separator
                    output.write("\n" + "=" * 80 + "\n")
                    output.write(f"FILE: {relative_path}\n")
                    output.write("=" * 80 + "\n\n")

                    output.write(content)
                    output.write("\n\n")

                except Exception as e:
                    print(f"Error reading {file_path}: {e}")

    print(f"\nDone! All files written to {OUTPUT_FILE}")


if __name__ == "__main__":
    write_project_to_note()
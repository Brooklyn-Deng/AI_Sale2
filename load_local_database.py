import os
import pickle
import numpy as np

class FaceDatabaseLoader:
    """
    A class to load face data from .bin files in the face_database directory
    and store user_id, name, cls, feature, and image in separate NumPy arrays.
    """
    def __init__(self, database_path="face_database"):
        """
        Initialize the FaceDatabaseLoader.

        Args:
            database_path (str): Path to the directory containing .bin files.
        """
        self.database_path = database_path
        self.user_ids = None
        self.names = None
        self.classes = None
        self.teles = None
        self.face_encodings = None
        self.face_images = None

    def load_face_database(self):
        """
        Load all .bin files from the face_database directory and store data in NumPy arrays.

        Returns:
            bool: True if loading is successful, False otherwise.
        """
        # Initialize lists to store data
        user_ids = []
        names = []
        classes = []
        teles = []
        face_encodings = []
        face_images = []

        # List all .bin files in the database directory
        if not os.path.exists(self.database_path):
            print(f"Database directory {self.database_path} does not exist")
            return False

        bin_files = [f for f in os.listdir(self.database_path) if f.endswith(".bin")]

        if not bin_files:
            print(f"No .bin files found in {self.database_path}")
            return False

        # Load each .bin file
        for bin_file in bin_files:
            file_path = os.path.join(self.database_path, bin_file)
            try:
                with open(file_path, "rb") as f:
                    data = pickle.load(f)

                # Extract data from the loaded dictionary
                user_id = data["user_id"]
                name = data["name"]
                cls = data["cls"]
                tele = data["tele"]
                feature = pickle.loads(data["feature"])  # Deserialize feature
                image = pickle.loads(data["image"])      # Deserialize image

                # Append to respective lists
                user_ids.append(user_id)
                names.append(name)
                classes.append(cls)
                face_encodings.append(feature)
                face_images.append(image)
                teles.append(tele)

                print(f"Successfully loaded face data for {name} (ID: {user_id}) from {bin_file}")

            except Exception as e:
                print(f"Error loading {bin_file}: {str(e)}")
                continue

        # Convert lists to NumPy arrays
        try:
            self.user_ids = np.array(user_ids)
            self.names = np.array(names)
            self.classes = np.array(classes)
            self.teles = np.array(teles)
            self.face_encodings = np.array(face_encodings)
            self.face_images = np.array(face_images)

            print(f"Successfully loaded {len(self.user_ids)} face records")
            return True

        except Exception as e:
            print(f"Failed to convert data to NumPy arrays: {str(e)}")
            return False

    def get_face_data(self):
        """
        Get the loaded face data.

        Returns:
            tuple: (user_ids, names, classes, face_encodings, face_images) as NumPy arrays.
        """
        return (self.user_ids, self.names, self.classes, self.teles, self.face_encodings, self.face_images)

if __name__ == "__main__":
    # Example usage
    loader = FaceDatabaseLoader(database_path="face_database")
    success = loader.load_face_database()

    if success:
        user_ids, names, classes, teles, face_encodings, face_images = loader.get_face_data()
        print("\nLoaded Face Data Summary:")
        print(f"User IDs: {user_ids}")
        print(f"Names: {names}")
        print(f"TelephoneNumber: {teles}")
        print(f"Classes: {classes}")
        print(f"Face Encodings Shape: {face_encodings.shape}")
        print(f"Face Images Shape: {face_images.shape}")
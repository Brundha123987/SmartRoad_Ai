import cv2
import os


def preprocess_image(image_path):

    # Check whether image exists
    if not os.path.exists(image_path):
        print("Image not found:", image_path)
        return

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print("Unable to read image")
        return

    # Resize image
    resized = cv2.resize(image, (640, 480))

    # Convert to grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect edges
    edges = cv2.Canny(blurred, 50, 150)

    # Create output directory
    os.makedirs("ai/output", exist_ok=True)

    # Save processed images
    cv2.imwrite("ai/output/resized.jpg", resized)
    cv2.imwrite("ai/output/grayscale.jpg", gray)
    cv2.imwrite("ai/output/edges.jpg", edges)

    print("Image processing completed!")
    print("Processed images saved in ai/output/")


if __name__ == "__main__":

    image_path = "dataset/road.jpg"

    preprocess_image(image_path)
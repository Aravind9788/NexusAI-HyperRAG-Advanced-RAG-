import traceback

from vision.vision_handler import nexus_vision_handler


def test_vision_image():
    """
    Manual vision test.
    Change image_path before running.
    """

    image_path = r"D:\Advanced_rag\images.jpg"

    try:
        docs = nexus_vision_handler.analyze_visual_document(
            file_path=image_path,
            source_file="architecture.png",
        )

        if not docs:
            print("No meaningful visual context detected.")
            return

        print("\n" + "=" * 80)
        print("VISION ANALYSIS OUTPUT")
        print("=" * 80)

        for idx, doc in enumerate(docs, start=1):
            print(f"\nDocument #{idx}")
            print("-" * 80)
            print("CONTENT:")
            print(doc.page_content)
            print("\nMETADATA:")
            print(doc.metadata)

        print("\nVision test completed successfully.")

    except Exception as exc:
        print("\nVision test failed.")
        print(str(exc))
        traceback.print_exc()


if __name__ == "__main__":
    test_vision_image()
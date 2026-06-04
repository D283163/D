from backend.embeddings.multimodal_embedding import MultiModalEmbedding


def main():
    emb = MultiModalEmbedding()
    print("text dim:", len(emb.embed_text("测试文本")))
    print("clip text dim:", len(emb.embed_text_for_image_search("a dog")))
    print("把图片上传到 /api/upload 后，可以通过 /api/rag/ask 做以文搜图。")


if __name__ == "__main__":
    main()

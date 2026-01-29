dataset_name=wiki18_bge
index_path=./corpus/wiki-18-corpus/indexes/bge_Flat.index
corpus_path=./corpus/wiki-18-corpus/wiki18_100w.jsonl
retriever_model=BAAI/bge-base-en-v1.5
topk=8
retriever_name=bge

python search_r1/search/retrieval_server.py \
    --index_path $index_path \
    --corpus_path $corpus_path \
    --faiss_gpu \
    --retriever_model $retriever_model \
    --topk $topk    \
    --retriever_name $retriever_name
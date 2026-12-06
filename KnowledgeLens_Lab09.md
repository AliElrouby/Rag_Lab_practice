
1

Automatic Zoom
 
Lab 09  |  1 
Lab 09 Practice 
Case Study: KnowledgeLens  — Semantic Document Search  
1. Case background 
A university maintains a collection of laboratory guides and technical notes. Students often 
struggle to locate relevant material because keyword search depends on the terminology used 
in each document. The university requires a service that accepts natural-language questions, 
retrieves relevant passages and produces answers supported by the original sources. 
2. Assignment 
Develop an individual Python application that implements a small semantic search engine and a 
retrieval-augmented generation (RAG) pipeline. Use the Markdown guides from Labs 02–08 of 
the CSAI302 course repository as the document collection. A command-line interface is 
sufficient. No starter code is provided. 
Course repository: https://github.com/7ossam-amir/csai302-course 
3. Functional requirements 
3.1 Document indexing and embeddings 
Split the guides into passages using the configurable chunking method in Section 3.4. Convert 
passages and queries to vectors using the same TF-IDF or pretrained embedding model. Existing 
embedding libraries are permitted. 
3.2 Exact vector search 
Implement cosine similarity and exact k-nearest-neighbor (k-NN) search using NumPy. 
Compare the query with every stored vector and return the best k distinct passages with their 
scores. Use exact search as the reference for evaluating approximate search. 
3.3 Approximate search using HNSW 
Implement a simplified Hierarchical Navigable Small World (HNSW) index. Assign random 
maximum levels using a fixed seed, maintain neighbor lists for each layer and select an entry 
point. Every indexed vector must occur at layer 0. 
For construction, connecting each new vector to up to M nearest existing vectors in each of its 
layers is sufficient; exhaustive neighbor selection is permitted. At query time, navigate upper 
layers greedily and explore multiple candidates at layer 0 using a visited set and a priority 
queue. Expose M and ef as configurable parameters, and return the best k distinct results. Full 
production HNSW construction and pruning are not required. 
  
 
Lab 09  |  2 
3.4 Retrieval-augmented generation 
Develop a question-answering pipeline that uses the implemented vector search methods to 
retrieve evidence from the course guides. The following operations must be implemented and 
accessible through the application. 
a. Document chunking and metadata. Implement configurable chunk size and overlap (in 
words). Assign each chunk a unique identifier, source file path and text. Preserve section 
headings where available. Ensure that no empty chunks are indexed. 
b. Retrieval and ranking. Embed each question and retrieve the top k chunks using either 
exact k-NN or HNSW. Return the chunk identifiers, source paths, text and cosine similarity 
scores in ranked order. Make k and the search method configurable. 
c. Context and prompt construction. Construct a numbered context from the retrieved chunks. 
Include the question and instructions to answer only from the supplied evidence and cite the 
relevant passages. Provide a debug option that displays the complete prompt before answer 
generation. 
d. Answer generation and citations. Use an existing language model or an offline extractive 
method to produce an answer based on the retrieved context. Each factual answer must include 
citations that resolve to actual retrieved chunks. Display the answer and its source references; 
do not invent source identifiers. 
e. Insufficient evidence. Implement a configurable minimum similarity threshold or another 
documented evidence rule. Return an explicit insufficient-evidence response when the query 
has no usable embedding or no retrieved passage meets the evidence rule. Do not treat a 
similarity threshold alone as proof that an answer is supported. 
f. Query inspection. Provide a diagnostic mode showing the search method, ranked retrieval 
results, constructed prompt, final answer and citation references. This output must allow a user 
to identify whether a failure occurred during retrieval or answer generation. 
3.5 RAG evaluation 
Prepare five questions: one direct factual question, one paraphrased question, one question 
requiring information from two passages, one unrelated question and one misleading question 
containing an unsupported premise. Identify the expected source(s) for each answerable 
question before running the experiment. 
For the five questions, record the retrieved sources, scores, answers, citations and whether the 
answers are supported by the source text. For one answerable question, compare k = 2 and k = 
5, and compare two chunking configurations (for example, 100 words with 20-word overlap and 
200 words with 40-word overlap). Use the same embedding model and search method for these 
comparisons. Explain one retrieval or generation failure, or a limitation revealed by the results. 
  

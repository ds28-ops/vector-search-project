import os
import json
import time
from google.cloud import aiplatform
from google.cloud import storage
from vertexai.language_models import TextEmbeddingModel

# Your actual project configuration
PROJECT_ID = "rag-task-477118"
REGION = "us-central1"
BUCKET_NAME = f"{PROJECT_ID}-vector-search"
EMBEDDING_MODEL = "text-embedding-004"
DIMENSIONS = 768

# Set credentials
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/Users/dhruvsridhar/RAG_Task/rag-task-477118-640d2bc11f20.json"

# Initialize Vertex AI
aiplatform.init(project=PROJECT_ID, location=REGION)

def get_existing_index():
    """Get existing index if it exists"""
    print("\nChecking for existing index...")
    indexes = aiplatform.MatchingEngineIndex.list()
    for idx in indexes:
        if idx.display_name == "vector-search-index":
            print(f"✓ Found existing index: {idx.resource_name}")
            return idx
    return None

def get_existing_endpoint():
    """Get existing endpoint if it exists"""
    print("\nChecking for existing endpoint...")
    endpoints = aiplatform.MatchingEngineIndexEndpoint.list()
    for ep in endpoints:
        if ep.display_name == "vector-search-endpoint":
            print(f"✓ Found existing endpoint: {ep.resource_name}")
            return ep
    return None

def deploy_index_to_endpoint(index, endpoint):
    """Deploy index to endpoint with correct machine type for brute force"""
    print("\nDeploying index to endpoint...")
    print("(This will take 20-30 minutes...)")
    
    deployed_index_id = f"deployed_index_{int(time.time())}"
    
    # For brute force with default shard size, don't specify machine_type
    # Let Vertex AI choose automatically, or use e2-standard-16
    endpoint.deploy_index(
        index=index,
        deployed_index_id=deployed_index_id,
        display_name="deployed-vector-search-index",
        # Remove machine_type - let it auto-select based on shard size
        min_replica_count=1,
        max_replica_count=1
    )
    
    print(f"✓ Index deployed to endpoint")
    print(f"  Deployed Index ID: {deployed_index_id}")
    return deployed_index_id

def extract_ids(index, endpoint):
    """Extract the numeric IDs from resource names"""
    index_id = index.resource_name.split('/')[-1]
    endpoint_id = endpoint.resource_name.split('/')[-1]
    return index_id, endpoint_id

def main():
    print("="*60)
    print("Vertex AI Vector Search Deployment")
    print("="*60)
    print(f"Project: {PROJECT_ID}")
    print(f"Region: {REGION}")
    print("="*60)
    
    try:
        # Get existing resources
        index = get_existing_index()
        if not index:
            print("❌ No index found. Please create index first.")
            return
        
        endpoint = get_existing_endpoint()
        if not endpoint:
            print("❌ No endpoint found. Please create endpoint first.")
            return
        
        # Deploy index to endpoint (let it auto-select machine type)
        deployed_index_id = deploy_index_to_endpoint(index, endpoint)
        
        # Extract IDs
        index_id, endpoint_id = extract_ids(index, endpoint)
        
        # Print results
        print("\n" + "="*60)
        print("SUCCESS! Add these to your .env file:")
        print("="*60)
        print(f"\nVECTOR_SEARCH_INDEX_ID={index_id}")
        print(f"VECTOR_SEARCH_ENDPOINT_ID={endpoint_id}")
        print(f"DEPLOYED_INDEX_ID={deployed_index_id}")
        print("\n" + "="*60)
        print("\n⚠️  NOTE: This will use an e2-standard-16 machine")
        print("which is the default for brute force indexes.")
        print("Cost: ~$0.15/hour on GCP free tier")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
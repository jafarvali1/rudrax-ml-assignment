#!/usr/bin/env python3
"""
Automated API Testing Script
Tests all endpoints of the News Classification API
"""

import requests
import json
import time
from typing import Dict, Any

BASE_URL = "http://localhost:8000"

# Test data for different categories
TEST_CASES = [
    {
        "text": "Tesla stock surges after quarterly earnings beat expectations",
        "expected_category": "BUSINESS"
    },
    {
        "text": "New COVID-19 vaccine shows promising results in clinical trials",
        "expected_category": "WELLNESS"
    },
    {
        "text": "Lakers win NBA championship in thrilling game 7",
        "expected_category": "SPORTS"
    },
    {
        "text": "Apple announces new iPhone with revolutionary camera technology",
        "expected_category": "TECH"
    },
    {
        "text": "President announces new economic policy to boost job growth",
        "expected_category": "POLITICS"
    },
    {
        "text": "Scientists discover new species in Amazon rainforest",
        "expected_category": "SCIENCE"
    },
    {
        "text": "Netflix releases new season of popular series",
        "expected_category": "ENTERTAINMENT"
    },
    {
        "text": "Earthquake hits California, no major damage reported",
        "expected_category": "WORLD NEWS"
    }
]


def test_health_check() -> bool:
    """Test the health check endpoint"""
    print("\n" + "="*60)
    print("TEST 1: Health Check Endpoint")
    print("="*60)
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Response: {json.dumps(data, indent=2)}")
            
            if data.get("status") == "healthy" and data.get("model_loaded"):
                print("PASS: Health check successful")
                return True
            else:
                print("FAIL: Unexpected health status")
                return False
        else:
            print(f"FAIL: Expected 200, got {response.status_code}")
            return False
            
    except Exception as e:
        print(f"FAIL: {str(e)}")
        return False


def test_predictions() -> bool:
    """Test prediction endpoint with multiple examples"""
    print("\n" + "="*60)
    print("TEST 2: Prediction Endpoint")
    print("="*60)
    
    all_passed = True
    results = []
    
    for i, test_case in enumerate(TEST_CASES, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Input: {test_case['text'][:60]}...")
        
        try:
            response = requests.post(
                f"{BASE_URL}/predict",
                json={"text": test_case["text"]},
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                predicted = data.get("predicted_category")
                confidence = data.get("confidence")
                
                print(f"Predicted: {predicted}")
                print(f"Confidence: {confidence:.4f}")
                
                # Validate response structure
                if predicted and isinstance(confidence, (int, float)):
                    if 0 <= confidence <= 1:
                        print(f"Valid prediction")
                        results.append({
                            "text": test_case["text"][:50],
                            "predicted": predicted,
                            "confidence": confidence
                        })
                    else:
                        print(f"Invalid confidence: {confidence}")
                        all_passed = False
                else:
                    print(f"Invalid response structure")
                    all_passed = False
            else:
                print(f"FAIL: Status code {response.status_code}")
                all_passed = False
                
        except Exception as e:
            print(f"FAIL: {str(e)}")
            all_passed = False
    
    # Print summary
    print("\n" + "-"*60)
    print("PREDICTION SUMMARY:")
    print("-"*60)
    for result in results:
        print(f"{result['predicted']:20} ({result['confidence']:.3f}) - {result['text']}...")
    
    if all_passed:
        print("\nPASS: All predictions successful")
    else:
        print("\nFAIL: Some predictions failed")
    
    return all_passed


def test_statistics() -> bool:
    """Test statistics endpoint"""
    print("\n" + "="*60)
    print("TEST 3: Statistics Endpoint")
    print("="*60)
    
    try:
        response = requests.get(f"{BASE_URL}/stats")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Response: {json.dumps(data, indent=2)}")
            
            if "total_predictions" in data:
                print(f"PASS: Statistics retrieved successfully")
                print(f"Total predictions: {data['total_predictions']}")
                return True
            else:
                print("FAIL: Missing total_predictions field")
                return False
        else:
            print(f"FAIL: Expected 200, got {response.status_code}")
            return False
            
    except Exception as e:
        print(f"FAIL: {str(e)}")
        return False


def test_recent_predictions() -> bool:
    """Test recent predictions endpoint"""
    print("\n" + "="*60)
    print("TEST 4: Recent Predictions Endpoint")
    print("="*60)
    
    try:
        response = requests.get(f"{BASE_URL}/recent?limit=5")
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Retrieved {len(data)} recent predictions")
            
            if len(data) > 0:
                print("\nSample prediction:")
                print(json.dumps(data[0], indent=2))
                print(f"PASS: Recent predictions retrieved")
                return True
            else:
                print("WARNING: No predictions in database yet")
                return True
        else:
            print(f"FAIL: Expected 200, got {response.status_code}")
            return False
            
    except Exception as e:
        print(f"FAIL: {str(e)}")
        return False


def test_edge_cases() -> bool:
    """Test edge cases"""
    print("\n" + "="*60)
    print("TEST 5: Edge Cases")
    print("="*60)
    
    all_passed = True
    
    # Test 1: Empty text
    print("\n--- Edge Case 1: Empty text ---")
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json={"text": ""},
            headers={"Content-Type": "application/json"}
        )
        # Should either handle gracefully or return error
        print(f"Status: {response.status_code}")
        if response.status_code in [200, 400, 422]:
            print("Handled appropriately")
        else:
            print(f"Unexpected status: {response.status_code}")
    except Exception as e:
        print(f"FAIL: {str(e)}")
        all_passed = False
    
    # Test 2: Very long text
    print("\n--- Edge Case 2: Very long text ---")
    try:
        long_text = "Breaking news " * 100
        response = requests.post(
            f"{BASE_URL}/predict",
            json={"text": long_text},
            headers={"Content-Type": "application/json"}
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Predicted: {data.get('predicted_category')}")
            print("Handled long text")
        else:
            print(f"Status: {response.status_code}")
    except Exception as e:
        print(f"FAIL: {str(e)}")
        all_passed = False
    
    return all_passed


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("NEWS CLASSIFICATION API - AUTOMATED TESTING")
    print("="*60)
    print(f"Base URL: {BASE_URL}")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check if server is running
    print("\nChecking if API server is running...")
    try:
        requests.get(f"{BASE_URL}/health", timeout=2)
        print("Server is running")
    except:
        print("ERROR: API server is not running!")
        print("Please start the server with: uvicorn api.main:app --reload")
        return
    
    # Run all tests
    results = {
        "Health Check": test_health_check(),
        "Predictions": test_predictions(),
        "Statistics": test_statistics(),
        "Recent Predictions": test_recent_predictions(),
        "Edge Cases": test_edge_cases()
    }
    
    # Print final summary
    print("\n" + "="*60)
    print("FINAL TEST SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"{test_name:25} {status}")
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    print("-"*60)
    print(f"Total: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\nALL TESTS PASSED!")
    else:
        print(f"\nWARNING: {total_tests - passed_tests} test(s) failed")
    
    print("="*60)


if __name__ == "__main__":
    main()

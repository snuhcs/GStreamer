//
//  GaussianAttributes.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//
#pragma once
#include <iostream>
#include <unordered_map>
#include <string>
#include <vector>

// Structure to hold attribute information
struct Attribute {
    int id;
    int numFloats;
};

// Class to manage attributes
class GaussianAttributes {
public:
    GaussianAttributes() {
        // Initialize attributes
        addAttribute("mean", 3);
        addAttribute("color_feature", 9);
        addAttribute("trbf_center", 1);
        addAttribute("trbf_scale", 1);
        addAttribute("motion", 9);
        addAttribute("opacity", 1);
        addAttribute("rotation", 4);
        addAttribute("scale", 3);
        addAttribute("omega", 4);
    }

    // Method to query attribute information by name
    bool getAttributeInfoByName(const std::string& name, int& id, int& numFloats) const {
        auto it = attributesByName.find(name);
        if (it != attributesByName.end()) {
            id = it->second.id;
            numFloats = it->second.numFloats;
            return true;
        }
        return false;
    }

    // Method to query attribute information by ID
    bool getAttributeInfoById(int id, std::string& name, int& numFloats) const {
        auto it = attributesById.find(id);
        if (it != attributesById.end()) {
            name = it->second.first;
            numFloats = it->second.second;
            return true;
        }
        return false;
    }

private:
    std::unordered_map<std::string, Attribute> attributesByName;
    std::unordered_map<int, std::pair<std::string, int>> attributesById;
    int nextId = 0;

    // Helper method to add attributes
    void addAttribute(const std::string& name, int numFloats) {
        attributesByName[name] = { nextId, numFloats };
        attributesById[nextId] = { name, numFloats };
        nextId++;
    }
};

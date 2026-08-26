//
//  GaussianModel.h
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#ifndef GAUSSIANMODEL_H
#define GAUSSIANMODEL_H

#include <map>
#include <memory>
#include <string>
#include "GaussianAttributes.h"

typedef std::map<std::string, std::shared_ptr<float[]>> data_map_t;
typedef std::map<std::string, size_t> colsize_map_t;

class GaussianModel {
public:

  static std::shared_ptr<GaussianModel> load(std::string model_type,
                                             std::string path);
    static std::shared_ptr<GaussianModel> createEmpty(std::string model_type, size_t num_points);
  virtual void save(std::string path) const = 0;
  size_t getNumPoints() const { return num_points; }
  GaussianModel(size_t num_points, std::shared_ptr<data_map_t> data,
                std::shared_ptr<colsize_map_t> colsize)
      : num_points(num_points), mData(data), mColsize(colsize) {}
  std::shared_ptr<float[]> getData(std::string attribute) {
    return mData->at(attribute);
  }
  void setData(std::string attribute, std::shared_ptr<float[]> data) {
    mData->at(attribute) = data;
  }
  size_t getColumnSize(std::string attribute) {
    return mColsize->at(attribute);
  }

protected:
  size_t num_points;
  std::shared_ptr<data_map_t> mData;
  std::shared_ptr<colsize_map_t> mColsize;
};

class SpacetimeModel : public GaussianModel {
public:
  static const int colorFeatureSize;
  static std::shared_ptr<SpacetimeModel> load(std::string path);
  static std::shared_ptr<SpacetimeModel> createEmpty(size_t num_points);
  SpacetimeModel(size_t num_points, std::shared_ptr<data_map_t> data,
                 std::shared_ptr<colsize_map_t> colsize)
      : GaussianModel(num_points, data, colsize) {}
  void save(std::string path) const override;
};

class SHGaussianModel : public GaussianModel {
public:
  static const int max_sh_degree;
  static const int colorFeatureSize;
  static const int len_extras;
  static std::shared_ptr<SHGaussianModel> load(std::string path);
  static std::shared_ptr<SHGaussianModel> createEmpty(size_t num_points);
  void save(std::string path) const override;
  SHGaussianModel(size_t num_points, std::shared_ptr<data_map_t> data,
                  std::shared_ptr<colsize_map_t> colsize)
      : GaussianModel(num_points, data, colsize) {}
};

#endif // GAUSSIANMODEL_H

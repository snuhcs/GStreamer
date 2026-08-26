//
//  GaussianModel.cpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#include "GaussianModel.h"

#include <math.h>
#include <memory>
#include <string>
#include <tuple>

#include "happly.h"

const int SHGaussianModel::max_sh_degree = 3;
const int SHGaussianModel::colorFeatureSize =
    3 * (max_sh_degree + 1) * (max_sh_degree + 1);
const int SHGaussianModel::len_extras = colorFeatureSize - 3;
const int SpacetimeModel::colorFeatureSize = 9;

std::tuple<size_t, std::shared_ptr<data_map_t>, std::shared_ptr<colsize_map_t>>
parseCommonAttributes(std::shared_ptr<happly::PLYData> plyData) {
  auto &vertices = plyData->getElement("vertex");
  std::vector<float> x = vertices.getProperty<float>("x");
  std::vector<float> y = vertices.getProperty<float>("y");
  std::vector<float> z = vertices.getProperty<float>("z");
  size_t num_points = vertices.count;

  std::shared_ptr<float[]> mMeans(new float[3 * num_points]);
  std::shared_ptr<float[]> opacity(new float[num_points]);
  std::shared_ptr<float[]> mScales(new float[3 * num_points]);
  std::shared_ptr<float[]> mRotations(new float[4 * num_points]);

  for (int i = 0; i < num_points; i++) {
    mMeans[i * 3 + 0] = x[i];
    mMeans[i * 3 + 1] = y[i];
    mMeans[i * 3 + 2] = z[i];
  }

  std::vector<float> opac = vertices.getProperty<float>("opacity");

  for (int i = 0; i < num_points; i++) {
    opacity[i] = 1 / (1 + std::exp(-opac[i]));
  }

  std::vector<float> scales_0 = vertices.getProperty<float>("scale_0");
  std::vector<float> scales_1 = vertices.getProperty<float>("scale_1");
  std::vector<float> scales_2 = vertices.getProperty<float>("scale_2");

  for (int i = 0; i < num_points; i++) {
    mScales[i * 3 + 0] = exp(scales_0[i]);
    mScales[i * 3 + 1] = exp(scales_1[i]);
    mScales[i * 3 + 2] = exp(scales_2[i]);
  }

  std::vector<float> rot_0 = vertices.getProperty<float>("rot_0");
  std::vector<float> rot_1 = vertices.getProperty<float>("rot_1");
  std::vector<float> rot_2 = vertices.getProperty<float>("rot_2");
  std::vector<float> rot_3 = vertices.getProperty<float>("rot_3");

  float rot_max[4] = {0, 0, 0, 0};
  float rot_min[4] = {10000, 10000, 10000, 10000};
  for (int i = 0; i < num_points; i++) {
    mRotations[i * 4 + 0] = rot_0[i];
    mRotations[i * 4 + 1] = rot_1[i];
    mRotations[i * 4 + 2] = rot_2[i];
    mRotations[i * 4 + 3] = rot_3[i];
    float norm = sqrt(rot_0[i] * rot_0[i] + rot_1[i] * rot_1[i] +
                      rot_2[i] * rot_2[i] + rot_3[i] * rot_3[i]);
    if (norm > 0.0) {
      mRotations[i * 4 + 0] /= norm;
      mRotations[i * 4 + 1] /= norm;
      mRotations[i * 4 + 2] /= norm;
      mRotations[i * 4 + 3] /= norm;
    }
  }

  auto data = std::make_shared<data_map_t>();
  auto colsize = std::make_shared<colsize_map_t>();
  data->insert(std::make_pair("mean", mMeans));
  data->insert(std::make_pair("opacity", opacity));
  data->insert(std::make_pair("scale", mScales));
  data->insert(std::make_pair("rotation", mRotations));
  colsize->insert(std::make_pair("mean", 3));
  colsize->insert(std::make_pair("opacity", 1));
  colsize->insert(std::make_pair("scale", 3));
  colsize->insert(std::make_pair("rotation", 4));

  return std::make_tuple(num_points, data, colsize);
}

std::tuple<std::shared_ptr<data_map_t>, std::shared_ptr<colsize_map_t>>
createEmptyCommonAttributes(size_t num_points) {
 

  std::shared_ptr<float[]> mMeans(new float[3 * num_points]);
  std::shared_ptr<float[]> opacity(new float[num_points]);
  std::shared_ptr<float[]> mScales(new float[3 * num_points]);
  std::shared_ptr<float[]> mRotations(new float[4 * num_points]);


  auto data = std::make_shared<data_map_t>();
  auto colsize = std::make_shared<colsize_map_t>();
  data->insert(std::make_pair("mean", mMeans));
  data->insert(std::make_pair("opacity", opacity));
  data->insert(std::make_pair("scale", mScales));
  data->insert(std::make_pair("rotation", mRotations));
  colsize->insert(std::make_pair("mean", 3));
  colsize->insert(std::make_pair("opacity", 1));
  colsize->insert(std::make_pair("scale", 3));
  colsize->insert(std::make_pair("rotation", 4));

  return std::make_tuple(data, colsize);
}


void wrapCommonAttributes(happly::PLYData &plyData, size_t num_points,
                          data_map_t &data, colsize_map_t &colsize) {
  plyData.addElement("vertex", num_points);
  auto &vertices = plyData.getElement("vertex");

  std::vector<float> x;
  std::vector<float> y;
  std::vector<float> z;
  for (size_t i = 0; i < num_points; i++) {
    x.push_back(data["mean"][3 * i + 0]);
    y.push_back(data["mean"][3 * i + 1]);
    z.push_back(data["mean"][3 * i + 2]);
  }
  vertices.addProperty<float>("x", x);
  vertices.addProperty<float>("y", y);
  vertices.addProperty<float>("z", z);

  for (int i = 0; i < num_points; i++) {
    data["mean"][i * 3 + 0] = x[i];
    data["mean"][i * 3 + 1] = y[i];
    data["mean"][i * 3 + 2] = z[i];
  }

  std::vector<float> opac;
  for (size_t i = 0; i < num_points; i++) {
    opac.push_back(-log(1 / data["opacity"][i] - 1));
  }
  vertices.addProperty<float>("opacity", opac);

  std::vector<float> scales_0;
  std::vector<float> scales_1;
  std::vector<float> scales_2;
  for (int i = 0; i < num_points; i++) {
    scales_0.push_back(log(data["scale"][i * 3 + 0]));
    scales_1.push_back(log(data["scale"][i * 3 + 1]));
    scales_2.push_back(log(data["scale"][i * 3 + 2]));
  }
  vertices.addProperty<float>("scale_0", scales_0);
  vertices.addProperty<float>("scale_1", scales_1);
  vertices.addProperty<float>("scale_2", scales_2);

  std::vector<float> rot_0;
  std::vector<float> rot_1;
  std::vector<float> rot_2;
  std::vector<float> rot_3;
  for (size_t i = 0; i < num_points; i++) {
    rot_0.push_back(data["rotation"][i * 4 + 0]);
    rot_1.push_back(data["rotation"][i * 4 + 1]);
    rot_2.push_back(data["rotation"][i * 4 + 2]);
    rot_3.push_back(data["rotation"][i * 4 + 3]);
  }
  vertices.addProperty<float>("rot_0", rot_0);
  vertices.addProperty<float>("rot_1", rot_1);
  vertices.addProperty<float>("rot_2", rot_2);
  vertices.addProperty<float>("rot_3", rot_3);
}

std::shared_ptr<SHGaussianModel> SHGaussianModel::createEmpty(size_t num_points) {

  std::shared_ptr<data_map_t> data;
  std::shared_ptr<colsize_map_t> colsize;
  std::tie(data, colsize) = createEmptyCommonAttributes(num_points);
    
    
  std::shared_ptr<float[]> mColorFeatures(
      new float[(3 + len_extras) * num_points]);
 
  data->insert(std::make_pair("color_feature", mColorFeatures));
  colsize->insert(std::make_pair("color_feature", colorFeatureSize));
  return std::make_shared<SHGaussianModel>(num_points, data, colsize);
}

std::shared_ptr<SHGaussianModel> SHGaussianModel::load(std::string path) {
  auto plyData = std::make_shared<happly::PLYData>(path, true);

  size_t num_points;
  std::shared_ptr<data_map_t> data;
  std::shared_ptr<colsize_map_t> colsize;
  std::tie(num_points, data, colsize) = parseCommonAttributes(plyData);

  auto &vertices = plyData->getElement("vertex");

  std::vector<float> f_dc_0 = vertices.getProperty<float>("f_dc_0");
  std::vector<float> f_dc_1 = vertices.getProperty<float>("f_dc_1");
  std::vector<float> f_dc_2 = vertices.getProperty<float>("f_dc_2");

  std::shared_ptr<float[]> mColorFeatures(
      new float[(3 + len_extras) * num_points]);
  for (int i = 0; i < num_points; i++) {
    mColorFeatures[i * colorFeatureSize + 0] = f_dc_0[i];
    mColorFeatures[i * colorFeatureSize + 1] = f_dc_1[i];
    mColorFeatures[i * colorFeatureSize + 2] = f_dc_2[i];
  }

  for (int i = 0; i < 15; i++) {
    std::vector<float> f_rest_cur_0 =
        vertices.getProperty<float>("f_rest_" + std::to_string(15 * 0 + i));
    std::vector<float> f_rest_cur_1 =
        vertices.getProperty<float>("f_rest_" + std::to_string(15 * 1 + i));
    std::vector<float> f_rest_cur_2 =
        vertices.getProperty<float>("f_rest_" + std::to_string(15 * 2 + i));

    for (int j = 0; j < num_points; j++) {
      mColorFeatures[j * colorFeatureSize + 3 + 3 * i + 0] = f_rest_cur_0[j];
      mColorFeatures[j * colorFeatureSize + 3 + 3 * i + 1] = f_rest_cur_1[j];
      mColorFeatures[j * colorFeatureSize + 3 + 3 * i + 2] = f_rest_cur_2[j];
    }
  }

  data->insert(std::make_pair("color_feature", mColorFeatures));
  colsize->insert(std::make_pair("color_feature", colorFeatureSize));
  return std::make_shared<SHGaussianModel>(num_points, data, colsize);
}

void SHGaussianModel::save(std::string path) const {
  happly::PLYData plyData;
  wrapCommonAttributes(plyData, num_points, *mData.get(), *mColsize.get());

  auto &vertices = plyData.getElement("vertex");

  std::vector<float> f_dc_0;
  std::vector<float> f_dc_1;
  std::vector<float> f_dc_2;
  for (int i = 0; i < num_points; i++) {
    f_dc_0.push_back(mData->at("color_feature")[i * colorFeatureSize + 0]);
    f_dc_1.push_back(mData->at("color_feature")[i * colorFeatureSize + 1]);
    f_dc_2.push_back(mData->at("color_feature")[i * colorFeatureSize + 2]);
  }
  vertices.addProperty<float>("f_dc_0", f_dc_0);
  vertices.addProperty<float>("f_dc_1", f_dc_1);
  vertices.addProperty<float>("f_dc_2", f_dc_2);

  for (int i = 0; i < 15; i++) {
    std::vector<float> f_rest_cur_0;
    std::vector<float> f_rest_cur_1;
    std::vector<float> f_rest_cur_2;
    for (int j = 0; j < num_points; j++) {
      f_rest_cur_0.push_back(
          mData->at("color_feature")[j * colorFeatureSize + 3 + 3 * i + 0]);
      f_rest_cur_1.push_back(
          mData->at("color_feature")[j * colorFeatureSize + 3 + 3 * i + 1]);
      f_rest_cur_2.push_back(
          mData->at("color_feature")[j * colorFeatureSize + 3 + 3 * i + 2]);
    }
    vertices.addProperty<float>("f_rest_" + std::to_string(15 * 0 + i),
                                f_rest_cur_0);
    vertices.addProperty<float>("f_rest_" + std::to_string(15 * 1 + i),
                                f_rest_cur_1);
    vertices.addProperty<float>("f_rest_" + std::to_string(15 * 2 + i),
                                f_rest_cur_2);
  }
  plyData.write(path, happly::DataFormat::Binary);
}

std::shared_ptr<SpacetimeModel> SpacetimeModel::load(std::string path) {
  auto plyData = std::make_shared<happly::PLYData>(path, true);
  auto &vertices = plyData->getElement("vertex");

  size_t num_points;
  std::shared_ptr<data_map_t> data;
  std::shared_ptr<colsize_map_t> colsize;
  std::tie(num_points, data, colsize) = parseCommonAttributes(plyData);

  std::vector<float> trbf_centers = vertices.getProperty<float>("trbf_center");

  std::shared_ptr<float[]> mTrbfCenters(new float[num_points]);
  for (int i = 0; i < num_points; i++) {
    mTrbfCenters[i] = trbf_centers[i];
  }
  data->insert(std::make_pair("trbf_center", mTrbfCenters));
  colsize->insert(std::make_pair("trbf_center", 1));

  std::vector<float> trbf_scales = vertices.getProperty<float>("trbf_scale");
  std::shared_ptr<float[]> mTrbfScales(new float[num_points]);
  for (int i = 0; i < num_points; i++) {
    mTrbfScales[i] = trbf_scales[i];
  }
  data->insert(std::make_pair("trbf_scale", mTrbfScales));
  colsize->insert(std::make_pair("trbf_scale", 1));

  std::vector<float> motions_0 = vertices.getProperty<float>("motion_0");
  std::vector<float> motions_1 = vertices.getProperty<float>("motion_1");
  std::vector<float> motions_2 = vertices.getProperty<float>("motion_2");
  std::vector<float> motions_3 = vertices.getProperty<float>("motion_3");
  std::vector<float> motions_4 = vertices.getProperty<float>("motion_4");
  std::vector<float> motions_5 = vertices.getProperty<float>("motion_5");
  std::vector<float> motions_6 = vertices.getProperty<float>("motion_6");
  std::vector<float> motions_7 = vertices.getProperty<float>("motion_7");
  std::vector<float> motions_8 = vertices.getProperty<float>("motion_8");
  std::shared_ptr<float[]> mMotions(new float[9 * num_points]);
  for (int i = 0; i < num_points; i++) {
    mMotions[i * 9 + 0] = motions_0[i];
    mMotions[i * 9 + 1] = motions_1[i];
    mMotions[i * 9 + 2] = motions_2[i];
    mMotions[i * 9 + 3] = motions_3[i];
    mMotions[i * 9 + 4] = motions_4[i];
    mMotions[i * 9 + 5] = motions_5[i];
    mMotions[i * 9 + 6] = motions_6[i];
    mMotions[i * 9 + 7] = motions_7[i];
    mMotions[i * 9 + 8] = motions_8[i];
  }
  data->insert(std::make_pair("motion", mMotions));
  colsize->insert(std::make_pair("motion", 9));

  std::shared_ptr<float[]> mColorFeatures(
      new float[colorFeatureSize * num_points]);
  std::vector<float> features_0 = vertices.getProperty<float>("f_dc_0");
  std::vector<float> features_1 = vertices.getProperty<float>("f_dc_1");
  std::vector<float> features_2 = vertices.getProperty<float>("f_dc_2");
  std::vector<float> features_3 = vertices.getProperty<float>("f_dc_3");
  std::vector<float> features_4 = vertices.getProperty<float>("f_dc_4");
  std::vector<float> features_5 = vertices.getProperty<float>("f_dc_5");
  std::vector<float> features_6 = vertices.getProperty<float>("f_t_0");
  std::vector<float> features_7 = vertices.getProperty<float>("f_t_1");
  std::vector<float> features_8 = vertices.getProperty<float>("f_t_2");
  for (int i = 0; i < num_points; i++) {
    mColorFeatures[i * colorFeatureSize + 0] = features_0[i];
    mColorFeatures[i * colorFeatureSize + 1] = features_1[i];
    mColorFeatures[i * colorFeatureSize + 2] = features_2[i];
    mColorFeatures[i * colorFeatureSize + 3] = features_3[i];
    mColorFeatures[i * colorFeatureSize + 4] = features_4[i];
    mColorFeatures[i * colorFeatureSize + 5] = features_5[i];
    mColorFeatures[i * colorFeatureSize + 6] = features_6[i];
    mColorFeatures[i * colorFeatureSize + 7] = features_7[i];
    mColorFeatures[i * colorFeatureSize + 8] = features_8[i];
  }
  data->insert(std::make_pair("color_feature", mColorFeatures));
  colsize->insert(std::make_pair("color_feature", colorFeatureSize));

  std::shared_ptr<float[]> mOmegas(new float[4 * num_points]);
  std::vector<float> omegas_0 = vertices.getProperty<float>("omega_0");
  std::vector<float> omegas_1 = vertices.getProperty<float>("omega_1");
  std::vector<float> omegas_2 = vertices.getProperty<float>("omega_2");
  std::vector<float> omegas_3 = vertices.getProperty<float>("omega_3");
  for (int i = 0; i < num_points; i++) {
    mOmegas[i * 4 + 0] = omegas_0[i];
    mOmegas[i * 4 + 1] = omegas_1[i];
    mOmegas[i * 4 + 2] = omegas_2[i];
    mOmegas[i * 4 + 3] = omegas_3[i];
  }
  data->insert(std::make_pair("omega", mOmegas));
  colsize->insert(std::make_pair("omega", 4));

  return std::make_shared<SpacetimeModel>(num_points, data, colsize);
}

std::shared_ptr<SpacetimeModel> SpacetimeModel::createEmpty(size_t num_points) {

  std::shared_ptr<data_map_t> data;
  std::shared_ptr<colsize_map_t> colsize;
  std::tie(data, colsize) = createEmptyCommonAttributes(num_points);



  std::shared_ptr<float[]> mTrbfCenters(new float[num_points]);
  
  data->insert(std::make_pair("trbf_center", mTrbfCenters));
  colsize->insert(std::make_pair("trbf_center", 1));

  std::shared_ptr<float[]> mTrbfScales(new float[num_points]);
  
  data->insert(std::make_pair("trbf_scale", mTrbfScales));
  colsize->insert(std::make_pair("trbf_scale", 1));

 
  std::shared_ptr<float[]> mMotions(new float[9 * num_points]);
  
  data->insert(std::make_pair("motion", mMotions));
  colsize->insert(std::make_pair("motion", 9));

  std::shared_ptr<float[]> mColorFeatures(
      new float[colorFeatureSize * num_points]);
  
  data->insert(std::make_pair("color_feature", mColorFeatures));
  colsize->insert(std::make_pair("color_feature", colorFeatureSize));

  std::shared_ptr<float[]> mOmegas(new float[4 * num_points]);
  
  data->insert(std::make_pair("omega", mOmegas));
  colsize->insert(std::make_pair("omega", 4));

  return std::make_shared<SpacetimeModel>(num_points, data, colsize);
}

void SpacetimeModel::save(std::string path) const {
  happly::PLYData plyData;
  wrapCommonAttributes(plyData, num_points, *mData.get(), *mColsize.get());

  auto &vertices = plyData.getElement("vertex");

  std::vector<float> trbf_centers;
  for (int i = 0; i < num_points; i++) {
    trbf_centers.push_back(mData->at("trbf_center")[i]);
  }
  vertices.addProperty<float>("trbf_center", trbf_centers);

  std::vector<float> trbf_scales;
  for (int i = 0; i < num_points; i++) {
    trbf_scales.push_back(mData->at("trbf_scale")[i]);
  }
  vertices.addProperty<float>("trbf_scale", trbf_scales);

  std::vector<float> motions_0;
  std::vector<float> motions_1;
  std::vector<float> motions_2;
  std::vector<float> motions_3;
  std::vector<float> motions_4;
  std::vector<float> motions_5;
  std::vector<float> motions_6;
  std::vector<float> motions_7;
  std::vector<float> motions_8;
  for (int i = 0; i < num_points; i++) {
    motions_0.push_back(mData->at("motion")[i * 9 + 0]);
    motions_1.push_back(mData->at("motion")[i * 9 + 1]);
    motions_2.push_back(mData->at("motion")[i * 9 + 2]);
    motions_3.push_back(mData->at("motion")[i * 9 + 3]);
    motions_4.push_back(mData->at("motion")[i * 9 + 4]);
    motions_5.push_back(mData->at("motion")[i * 9 + 5]);
    motions_6.push_back(mData->at("motion")[i * 9 + 6]);
    motions_7.push_back(mData->at("motion")[i * 9 + 7]);
    motions_8.push_back(mData->at("motion")[i * 9 + 8]);
  }
  vertices.addProperty<float>("motion_0", motions_0);
  vertices.addProperty<float>("motion_1", motions_1);
  vertices.addProperty<float>("motion_2", motions_2);
  vertices.addProperty<float>("motion_3", motions_3);
  vertices.addProperty<float>("motion_4", motions_4);
  vertices.addProperty<float>("motion_5", motions_5);
  vertices.addProperty<float>("motion_6", motions_6);
  vertices.addProperty<float>("motion_7", motions_7);
  vertices.addProperty<float>("motion_8", motions_8);

  std::vector<float> features_0;
  std::vector<float> features_1;
  std::vector<float> features_2;
  std::vector<float> features_3;
  std::vector<float> features_4;
  std::vector<float> features_5;
  std::vector<float> features_6;
  std::vector<float> features_7;
  std::vector<float> features_8;

  for (int i = 0; i < num_points; i++) {
    features_0.push_back(mData->at("color_feature")[i * 9 + 0]);
    features_1.push_back(mData->at("color_feature")[i * 9 + 1]);
    features_2.push_back(mData->at("color_feature")[i * 9 + 2]);
    features_3.push_back(mData->at("color_feature")[i * 9 + 3]);
    features_4.push_back(mData->at("color_feature")[i * 9 + 4]);
    features_5.push_back(mData->at("color_feature")[i * 9 + 5]);
    features_6.push_back(mData->at("color_feature")[i * 9 + 6]);
    features_7.push_back(mData->at("color_feature")[i * 9 + 7]);
    features_8.push_back(mData->at("color_feature")[i * 9 + 8]);
  }
  vertices.addProperty<float>("f_dc_0", features_0);
  vertices.addProperty<float>("f_dc_1", features_1);
  vertices.addProperty<float>("f_dc_2", features_2);
  vertices.addProperty<float>("f_dc_3", features_3);
  vertices.addProperty<float>("f_dc_4", features_4);
  vertices.addProperty<float>("f_dc_5", features_5);
  vertices.addProperty<float>("f_t_0", features_6);
  vertices.addProperty<float>("f_t_1", features_7);
  vertices.addProperty<float>("f_t_2", features_8);

  std::vector<float> omegas_0;
  std::vector<float> omegas_1;
  std::vector<float> omegas_2;
  std::vector<float> omegas_3;
  for (int i = 0; i < num_points; i++) {
    omegas_0.push_back(mData->at("omega")[i * 4 + 0]);
    omegas_1.push_back(mData->at("omega")[i * 4 + 1]);
    omegas_2.push_back(mData->at("omega")[i * 4 + 2]);
    omegas_3.push_back(mData->at("omega")[i * 4 + 3]);
  }
  vertices.addProperty<float>("omega_0", omegas_0);
  vertices.addProperty<float>("omega_1", omegas_1);
  vertices.addProperty<float>("omega_2", omegas_2);
  vertices.addProperty<float>("omega_3", omegas_3);

  plyData.write(path, happly::DataFormat::Binary);
}

std::shared_ptr<GaussianModel> GaussianModel::load(std::string model_type,
                                                   std::string path) {
  if (model_type == "sh") {
    return SHGaussianModel::load(path);
  } else if (model_type == "spacetime") {
    return SpacetimeModel::load(path);
  } else {
    std::cerr << "Model type not supported: " << model_type << std::endl;
    exit(EXIT_FAILURE);
  }
}

std::shared_ptr<GaussianModel> GaussianModel::createEmpty(std::string model_type, size_t num_points) {
  if (model_type == "sh") {
    return SHGaussianModel::createEmpty(num_points);
  } else if (model_type == "spacetime") {
    return SpacetimeModel::createEmpty(num_points);
  } else {
    std::cerr << "Model type not supported: " << model_type << std::endl;
    exit(EXIT_FAILURE);
  }
}
